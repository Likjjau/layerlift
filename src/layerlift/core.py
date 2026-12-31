"""CPU-only Live2D part decomposition: segment, complete occlusions, export PSD.

No GPU, no API key, no model download.  Segmentation is classical
(colour clustering + connected components, or seeded region growing);
occlusion completion is reflection/diffusion inpainting (the painting
under a lifted part is invented by continuing its own gradient and
texture under the occluder) and is always labelled as approximate in
the manifest -- completed pixels are invented, never recovered
originals.
"""
from __future__ import annotations

import heapq
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Part:
    name: str
    mask: np.ndarray               # bool HxW, visible (original) pixels
    rgba: np.ndarray               # uint8 HxWx4, completed layer
    completed_mask: np.ndarray     # bool HxW, invented pixels only
    order: int = 0                 # draw order, 0 = back
    bleed: int | None = None       # per-part completion reach override
    # completion only under these front part names (eye white must
    # complete under its own iris/lash, not under front hair --
    # unrestricted, highlight specks grew invented discs under
    # hair strands above the eye)
    complete_only_under: tuple | None = None
    edge_mask: np.ndarray | None = None  # invented AA fringe outside mask

    @property
    def original_px(self) -> int:
        return int(self.mask.sum())

    @property
    def completed_px(self) -> int:
        return int(self.completed_mask.sum())

    def bbox(self):
        ys, xs = np.nonzero(self.mask | self.completed_mask)
        if len(xs) == 0:
            return (0, 0, 0, 0)
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    def pivot(self):
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return (0.0, 0.0)
        return (float(xs.mean()), float(ys.mean()))


# ---------------------------------------------------------------- segmentation

def _kmeans(pixels: np.ndarray, k: int, iters: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pixels), size=min(k, len(pixels)), replace=False)
    centers = pixels[idx].astype(np.float64)
    labels = np.zeros(len(pixels), dtype=np.int32)
    for _ in range(iters):
        d = ((pixels[:, None, :] - centers[None]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(len(centers)):
            m = labels == j
            if m.any():
                centers[j] = pixels[m].mean(0)
    return labels, centers


def _components(label_img: np.ndarray, valid: np.ndarray):
    """Connected components within equal labels (4-connectivity).

    Run-length union-find: one node per horizontal run of equal label,
    so detailed art costs runs, not pixels, in Python.
    """
    h, w = label_img.shape
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    roots = np.full((h, w), -1, dtype=np.int64)
    prev = []  # (x0, x1, label, run_id) for previous row
    for y in range(h):
        row_valid = valid[y]
        if not row_valid.any():
            prev = []
            continue
        lab = label_img[y]
        change = np.empty(w, bool)
        change[0] = True
        change[1:] = (lab[1:] != lab[:-1]) | (row_valid[1:] != row_valid[:-1])
        starts = np.nonzero(change & row_valid)[0]
        cur = []
        for x0 in starts:
            x1 = x0 + 1
            while x1 < w and row_valid[x1] and lab[x1] == lab[x0]:
                x1 += 1
            rid = len(parent)
            parent.append(rid)
            roots[y, x0:x1] = rid
            cur.append((int(x0), int(x1), lab[x0], rid))
        i = j = 0
        while i < len(prev) and j < len(cur):
            px0, px1, plab, prid = prev[i]
            cx0, cx1, clab, crid = cur[j]
            if px1 <= cx0:
                i += 1
            elif cx1 <= px0:
                j += 1
            else:
                if plab == clab:
                    union(prid, crid)
                if px1 < cx1:
                    i += 1
                elif cx1 < px1:
                    j += 1
                else:
                    i += 1; j += 1
        prev = cur
    if parent:
        lut = np.array([find(i) for i in range(len(parent))], dtype=np.int64)
        m = roots >= 0
        roots[m] = lut[roots[m]]
    return roots

_SEMANTIC = [  # (name, y-range fraction, test on mean rgb) -- heuristic only
    ("hair_back", (0.0, 0.45), lambda c: c.mean() < 110),
    ("face", (0.05, 0.45), lambda c: c[0] > 180 and c[0] > c[2] + 25),
    ("eyes", (0.1, 0.4), lambda c: c.max() - c.min() > 60),
    ("hair_front", (0.0, 0.35), lambda c: True),
    ("topwear", (0.3, 0.7), lambda c: True),
    ("bottomwear", (0.55, 1.0), lambda c: True),
    ("legs", (0.7, 1.0), lambda c: c[0] > 160 and c[0] > c[2] + 20),
    ("shoes", (0.85, 1.0), lambda c: True),
]


def _majority_smooth(label_img: np.ndarray, valid: np.ndarray, colors: int) -> np.ndarray:
    """3x3 majority filter on cluster labels: kills single-pixel colour
    speckle on painterly art before components are counted, which is
    what used to fragment detailed illustrations into confetti parts."""
    counts = np.zeros(label_img.shape + (colors,), np.int16)
    padded = np.pad(label_img, 1, constant_values=-1)
    for dy in range(3):
        for dx in range(3):
            nb = padded[dy:dy + label_img.shape[0], dx:dx + label_img.shape[1]]
            for c in range(colors):
                counts[..., c] += (nb == c)
    out = label_img.copy()
    out[valid] = counts[valid].argmax(1).astype(np.int32)
    return out


def _merge_small_and_similar(comp, rgba, alpha, max_parts, min_px, merge_dist=16.0):
    """Merge tiny components into their longest-border neighbour and
    merge adjacent components whose mean colours are near-identical
    (gradient shading split by clustering).  Returns component ids
    remapped so every opaque pixel belongs to a kept component --
    coverage is 100%, nothing is silently dropped as confetti."""
    ids, counts = np.unique(comp[alpha], return_counts=True)
    size = dict(zip(ids.tolist(), counts.tolist()))
    # adjacency border lengths between components
    pairs = []
    for a, b in ((comp[:, :-1], comp[:, 1:]), (comp[:-1], comp[1:])):
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            lo = np.minimum(a[m], b[m]); hi = np.maximum(a[m], b[m])
            pairs.append(np.stack([lo, hi], 1))
    border = {}
    if pairs:
        allp = np.concatenate(pairs)
        uniq, cnt = np.unique(allp, axis=0, return_counts=True)
        for (a, b), c in zip(uniq.tolist(), cnt.tolist()):
            border.setdefault(a, []).append((c, b))
            border.setdefault(b, []).append((c, a))
    parent = {i: i for i in size}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra; size[ra] += size[rb]
    # mean colours for similarity merges
    flat = comp[alpha]; pix = rgba[alpha][:, :3].astype(np.float64)
    means = {}
    order = np.argsort(flat, kind="stable")
    sorted_ids = flat[order]
    bounds = np.searchsorted(sorted_ids, list(size.keys()))
    keys = list(size.keys())
    for i, cid in enumerate(keys):
        lo = bounds[i]; hi = bounds[i + 1] if i + 1 < len(keys) else len(order)
        if hi > lo:
            means[cid] = pix[order[lo:hi]].mean(0)
    for a, nbs in border.items():
        for _, b in nbs:
            if a in means and b in means and np.linalg.norm(means[a] - means[b]) <= merge_dist:
                union(a, b)
    # absorb small / excess components into longest-border neighbour
    while True:
        roots = {}
        for i in size:
            roots.setdefault(find(i), 0)
        for r in roots:
            roots[r] = size[r]
        small = [r for r, sz in roots.items() if sz < min_px]
        if not small and len(roots) <= max_parts:
            break
        if len(roots) <= 1:
            break
        victim = min(small or roots, key=lambda r: roots[r])
        best, best_len = None, -1
        for member in [i for i in size if find(i) == victim]:
            for c, nb in border.get(member, []):
                if find(nb) != victim and c > best_len:
                    best, best_len = nb, c
        if best is None:
            break
        union(victim, best)
    lut = {i: find(i) for i in size}
    remap = np.full(int(comp.max()) + 1, -1, np.int64)
    for old, new in lut.items():
        remap[old] = new
    out = comp.copy()
    m = comp >= 0
    out[m] = remap[comp[m]]
    return out


def auto_segment(rgba: np.ndarray, max_parts: int = 16, colors: int = 14,
                 min_frac: float = 0.0015) -> list[Part]:
    """Split a transparent character image into colour-region parts."""
    alpha = rgba[..., 3] > 16
    if not alpha.any():
        raise ValueError("image has no opaque pixels (need transparent-background PNG)")
    ys, xs = np.nonzero(alpha)
    y0, y1 = ys.min(), ys.max()
    pixels = rgba[alpha][:, :3].astype(np.float64)
    # subsample for k-means speed, then assign all
    step = max(1, len(pixels) // 60000)
    _, centers = _kmeans(pixels[::step], colors)
    d = ((pixels[:, None, :] - centers[None]) ** 2).sum(-1)
    label_img = np.full(alpha.shape, -1, dtype=np.int32)
    label_img[alpha] = d.argmin(1)
    label_img = _majority_smooth(label_img, alpha, colors)
    comp = _components(label_img, alpha)
    comp = _merge_small_and_similar(comp, rgba, alpha, max_parts,
                                     max(24, min_frac * alpha.sum()))
    ids, counts = np.unique(comp[alpha], return_counts=True)
    keep = ids[np.argsort(-counts)]
    used, parts = {}, []
    for cid in keep:
        mask = comp == cid
        mean = rgba[mask][:, :3].mean(0)
        cy = (np.nonzero(mask)[0].mean() - y0) / max(1, y1 - y0)
        name = "part"
        for cand, (lo, hi), test in _SEMANTIC:
            if lo <= cy <= hi and test(mean) and cand not in used:
                name = cand
                break
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name}_{used[name]}"
        parts.append(Part(name, mask, np.zeros_like(rgba), np.zeros_like(mask)))
    # back-to-front: larger & higher parts behind, small details in front
    parts.sort(key=lambda p: (-p.original_px, p.pivot()[1]))
    for i, p in enumerate(parts):
        p.order = i
    return parts


def seed_segment(rgba: np.ndarray, seeds: list[dict], tol: float = 42.0) -> list[Part]:
    """Seeded region growing: seeds = [{name, points:[[x,y],...]}, ...].

    Each region grows from its points through pixels whose colour stays
    within ``tol`` of the seed colour.  Deterministic, no model needed --
    the precise route when auto naming guesses wrong.
    """
    alpha = rgba[..., 3] > 16
    h, w = alpha.shape
    img = rgba[..., :3].astype(np.float64)
    claimed = np.zeros((h, w), bool)
    parts = []
    for s in seeds:
        mask = np.zeros((h, w), bool)
        q = deque()
        ref = []
        for x, y in s["points"]:
            if 0 <= x < w and 0 <= y < h and alpha[y, x]:
                ref.append(img[y, x])
                q.append((x, y))
                mask[y, x] = True
        if not ref:
            raise ValueError(f"seed {s['name']!r} has no point on opaque pixels")
        refs = np.array(ref)
        while q:
            x, y = q.popleft()
            for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if (0 <= nx < w and 0 <= ny < h and alpha[ny, nx]
                        and not mask[ny, nx] and not claimed[ny, nx]
                        and np.linalg.norm(refs - img[ny, nx], axis=1).min() <= tol):
                    mask[ny, nx] = True
                    q.append((nx, ny))
        claimed |= mask
        parts.append(Part(s["name"], mask, np.zeros_like(rgba), np.zeros_like(mask)))
    rest = alpha & ~claimed
    if rest.sum() > 24:
        parts.append(Part("rest", rest, np.zeros_like(rgba), np.zeros_like(rest)))
    for i, p in enumerate(parts):
        p.order = i
    return parts



def _stroke_points(seed: dict):
    """Densified stroke polylines: chain links, hair strands and eye
    outlines are lines, not dots -- sparse dots let the flood leak
    across them."""
    pts = []
    for stroke in seed.get("strokes", []):
        for (x0, y0), (x1, y1) in zip(stroke, stroke[1:]):
            n = max(1, int(max(abs(x1 - x0), abs(y1 - y0)) // 2))
            for i in range(n + 1):
                pts.append((round(x0 + (x1 - x0) * i / n),
                            round(y0 + (y1 - y0) * i / n)))
    return pts


def _seed_points(seed: dict):
    return [tuple(pt) for pt in seed.get("points", [])] \
        + _stroke_points(seed)


def _snap_stroke_points(img, alpha, stroke_pts, refs, snap_r):
    """Snap off-colour stroke points onto the painted structure.

    Template/hand strokes only approximate a thin structure: on the
    swing art the accessory stroke runs ~37px east of the lower
    chain, on pale sky.  Those sky seed pixels start with a large
    colour penalty and get stolen by the background flood before
    they can expand, so the whole lower chain (y340-650) was never
    claimed -- the accessory layer ended at y337.  A stroke point
    whose colour is far from the part's seed colour therefore
    searches within ``snap_r`` for the pixel minimising
    colour-distance + 1.5 * spatial-distance and moves there if it
    lands on-colour; points already on the structure, and points
    with nothing on-colour nearby (a stroke crossing sky between
    links), keep their place and the usual seed penalty."""
    if not stroke_pts or len(refs) == 0:
        return stroke_pts
    h, w = alpha.shape
    xs = [x for x, _ in stroke_pts]
    ys = [y for _, y in stroke_pts]
    x0, x1 = max(0, min(xs) - snap_r), min(w, max(xs) + snap_r + 1)
    y0, y1 = max(0, min(ys) - snap_r), min(h, max(ys) + snap_r + 1)
    sub = img[y0:y1, x0:x1].reshape(-1, 3)
    dcol = np.full(len(sub), 1e9, np.float32)
    for i in range(0, len(sub), 200_000):
        d = np.linalg.norm(sub[i:i + 200_000, None] - refs[None], axis=2)
        dcol[i:i + 200_000] = d.min(1)
    dcol = dcol.reshape(y1 - y0, x1 - x0)
    dcol[~alpha[y0:y1, x0:x1]] = 1e9
    yy, xx = np.mgrid[-snap_r:snap_r + 1, -snap_r:snap_r + 1]
    spatial = 1.5 * np.hypot(xx, yy).astype(np.float32)
    out = []
    for x, y in stroke_pts:
        here = float(dcol[y - y0, x - x0])
        if here <= 45:
            out.append((x, y))
            continue
        wx0, wx1 = max(x0, x - snap_r), min(x1, x + snap_r + 1)
        wy0, wy1 = max(y0, y - snap_r), min(y1, y + snap_r + 1)
        window = dcol[wy0 - y0:wy1 - y0, wx0 - x0:wx1 - x0] \
            + spatial[wy0 - (y - snap_r):wy1 - (y - snap_r),
                      wx0 - (x - snap_r):wx1 - (x - snap_r)]
        j = int(np.argmin(window))
        sy, sx = wy0 + j // window.shape[1], wx0 + j % window.shape[1]
        if float(dcol[sy - y0, sx - x0]) < 45 \
                and float(window.flat[j]) < here:
            out.append((int(sx), int(sy)))
        else:
            out.append((x, y))
    return out


def _cleanup_islands(lab: np.ndarray, alpha: np.ndarray,
                     seed_mask: np.ndarray, min_px: int) -> np.ndarray:
    """Reassign tiny label islands (no seed inside) to the majority
    label around them.  Painterly texture otherwise leaves speckles
    of hair inside the face / face inside the hair, which read as
    dirty edges on the contact sheet and as flicker when rigged."""
    for _ in range(3):
        comp = _components(lab, alpha)
        ids, counts = np.unique(comp[alpha], return_counts=True)
        small = [i for i, c in zip(ids.tolist(), counts.tolist())
                 if c < min_px]
        changed = False
        for cid in small:
            m = comp == cid
            if seed_mask[m].any():
                continue
            ring = _dilate(m, 2) & alpha & ~m
            if not ring.any():
                continue
            vals, cnt = np.unique(lab[ring], return_counts=True)
            lab[m] = vals[cnt.argmax()]
            changed = True
        if not changed:
            break
    return lab


def _chamfer_distance(seed_mask: np.ndarray) -> np.ndarray:
    """Approximate Euclidean distance to the nearest seed pixel
    (two-pass chamfer, 1 / sqrt(2) weights; row-wise left/right
    propagation via cumulative-min so it stays vectorised).  Used for
    per-part ``radius``: the old Manhattan dilation made the allowed
    region a diamond, and on flat skin/sky the flood filled the whole
    diamond -- nose/eye/accessory parts came out as literal diamonds
    and side hair as arrowheads on the contact sheet."""
    h, w = seed_mask.shape
    d = np.where(seed_mask, 0.0, 1e9).astype(np.float64)
    diag = np.sqrt(2.0)
    xs = np.arange(w, dtype=np.float64)
    for _ in range(2):
        for y in range(h):  # forward: from row above, then left-to-right
            if y:
                up = d[y - 1]
                cand = up + 1.0
                cand[1:] = np.minimum(cand[1:], up[:-1] + diag)
                cand[:-1] = np.minimum(cand[:-1], up[1:] + diag)
                d[y] = np.minimum(d[y], cand)
            d[y] = xs + np.minimum.accumulate(d[y] - xs)
        for y in range(h - 1, -1, -1):  # backward: below, right-to-left
            if y < h - 1:
                dn = d[y + 1]
                cand = dn + 1.0
                cand[1:] = np.minimum(cand[1:], dn[:-1] + diag)
                cand[:-1] = np.minimum(cand[:-1], dn[1:] + diag)
                d[y] = np.minimum(d[y], cand)
            d[y] = -xs + np.minimum.accumulate((d[y] + xs)[::-1])[::-1]
    return d


def watershed_segment(rgba: np.ndarray, seeds: list[dict],
                      step_cost: float = 0.25,
                      edge_scale: float = 14.0,
                      color_weight: float = 0.0008,
                      radial_weight: float = 4.5,
                      seed_color_penalty: float = 10.0,
                      min_island: int = 90) -> list[Part]:
    """Seeded watershed with edge snapping + seed-colour model.

    Every opaque pixel is assigned to exactly one seed part by a
    Dijkstra flood whose step cost is

        step_cost + (gradient/edge_scale)**2
                  + color_weight * colour_distance_to_seed_colours**2 (capped)

    The squared gradient term is the important part: crossing a
    strong painted edge (dark hair over a pale face, gradient ~100)
    costs ~20, while texture inside a part (gradient ~8) costs
    ~0.1, so boundaries snap to the painted edge instead of cutting
    through flat areas by seed proximity -- the failure mode of a
    plain gradient+distance flood on dark, low-contrast art.  The
    colour term (distance to the nearest colour sampled at that
    part's seed points/strokes) keeps a dark part from swallowing a
    pale neighbour and vice versa.  Seeds may carry ``strokes``
    (polylines) for thin structures such as chains and strands.
    Parts with ``radius`` also pay a soft radial cost growing with
    (distance-to-seed / radius)**2 per step, on top of the hard disc
    limit: in flat areas (skin, sky) a radius part now hugs its seed
    stroke instead of filling the whole disc/diamond by proximity,
    while along a painted structure (eye line, chain, hair strand)
    the low gradient keeps it claiming the structure itself.
    Tiny seed-less islands are cleaned into their surroundings.

    Route for finished painterly illustrations and non-transparent
    scenes: seed the background too, then drop it for a cutout or
    keep it as the back PSD layer."""
    alpha = rgba[..., 3] > 16
    if not alpha.any():
        raise ValueError("image has no opaque pixels")
    h, w = alpha.shape
    img = rgba[..., :3].astype(np.float32)
    gx = np.zeros((h, w), np.float32); gy = np.zeros((h, w), np.float32)
    gx[:, :-1] = np.linalg.norm(img[:, 1:] - img[:, :-1], axis=2)
    gy[:-1] = np.linalg.norm(img[1:] - img[:-1], axis=2)
    grad = np.maximum(gx, gy)
    edge = ((grad / edge_scale) ** 2).ravel().tolist()
    opaque = alpha.ravel().tolist()
    # per-part colour distance (min over colours sampled at seeds)
    flat = img.reshape(-1, 3)
    color_cost = []
    seed_pts = []
    seed_refs = []
    for s in seeds:
        pts = [(x, y) for x, y in _seed_points(s)
               if 0 <= x < w and 0 <= y < h and alpha[y, x]]
        if not pts:
            raise ValueError(f"seed {s['name']!r} has no point on opaque pixels")
        ref_pts = [(x, y) for x, y in s.get("points", [])
                   if 0 <= x < w and 0 <= y < h and alpha[y, x]] or pts
        refs = np.array([img[y, x] for x, y in ref_pts])
        seed_refs.append(refs)
        # stroke points that miss the structure (template stroke
        # beside a chain) snap onto it before seeding the flood
        stroke_pts = [(x, y) for x, y in _stroke_points(s)
                      if 0 <= x < w and 0 <= y < h and alpha[y, x]]
        if stroke_pts:
            # search wider than the claim radius: the stroke offset
            # it must correct can exceed the part's own width
            snap_r = int(min(48, max(24, (s.get("radius") or 24) * 1.5)))
            snapped = _snap_stroke_points(img, alpha, stroke_pts,
                                          refs, snap_r)
            pts = [(x, y) for x, y in s.get("points", [])
                   if 0 <= x < w and 0 <= y < h and alpha[y, x]] + snapped
        seed_pts.append(pts)
        # chunked min-distance to reference colours
        best = np.full(len(flat), 1e9, np.float32)
        for i in range(0, len(flat), 200_000):
            d = np.linalg.norm(flat[i:i + 200_000, None] - refs[None], axis=2)
            best[i:i + 200_000] = d.min(1)
        # quadratic in colour distance (capped): texture near the seed
        # colour is almost free, a far colour (pale sky vs dark chain,
        # skin vs dark eye) is expensive per step -- linear cost let
        # dark parts leak into pale sky through strand gaps
        color_cost.append((np.minimum(best, 120.0) ** 2
                           * color_weight).tolist())
    # optional per-part radius: thin structures (chains, ropes, eyes)
    # may only claim pixels within ``radius`` px of their seeds, so a
    # stroke fencing off a wedge of sky cannot swallow the wedge
    allowed = []
    for i, s in enumerate(seeds):
        if s.get("radius"):
            m = np.zeros((h, w), bool)
            for x, y in seed_pts[i]:
                m[y, x] = True
            dist_seed = _chamfer_distance(m)
            radius = float(s["radius"])
            allowed.append((dist_seed <= radius).ravel().tolist())
            if radial_weight:
                radial = radial_weight * np.minimum(dist_seed / radius, 1.0) ** 2
                color_cost[i] = (np.asarray(color_cost[i], np.float32)
                                 + radial.ravel().astype(np.float32)).tolist()
        else:
            allowed.append(None)
    labels = [-1] * (h * w)
    dist = [float("inf")] * (h * w)
    heap = []
    for i, pts in enumerate(seed_pts):
        for x, y in pts:
            idx = y * w + x
            # a stroke pixel whose colour is far from the part's seed
            # colour (stroke crossing sky between chain links, skin
            # between lashes) must not seed the flood for free: it
            # starts with a colour penalty, so the neighbour part can
            # still claim it, while on-structure pixels start at ~0
            dcol = np.linalg.norm(seed_refs[i] - img[y, x], axis=1).min()
            d0 = seed_color_penalty * color_weight * min(dcol, 120.0) ** 2
            if d0 < dist[idx]:
                labels[idx] = i
                dist[idx] = d0
                heapq.heappush(heap, (d0, idx))
    last_row = w * (h - 1)
    while heap:
        d, idx = heapq.heappop(heap)
        if d > dist[idx]:
            continue
        li = labels[idx]; x = idx % w
        cc = color_cost[li]
        for n in ((idx - 1) if x > 0 else -1,
                  (idx + 1) if x < w - 1 else -1,
                  (idx - w) if idx >= w else -1,
                  (idx + w) if idx < last_row else -1):
            if n >= 0 and opaque[n] and (allowed[li] is None or allowed[li][n]):
                nd = d + step_cost + edge[n] + cc[n]
                if nd < dist[n]:
                    dist[n] = nd
                    labels[n] = li
                    heapq.heappush(heap, (nd, n))
    lab = np.array(labels, np.int32).reshape(h, w)
    # radius-restricted parts can enclose a pocket they may not enter
    # and no other label can cross their claimed frontier to reach:
    # fill unclaimed opaque pixels from the nearest claimed label so
    # the partition really covers every pixel
    unclaimed = alpha & (lab < 0)
    if unclaimed.any():
        frontier = alpha & (lab >= 0)
        seed_edge = frontier & (_dilate(unclaimed, 1))
        heap = [(0.0, int(y) * w + int(x))
                for y, x in zip(*np.nonzero(seed_edge))]
        heapq.heapify(heap)
        seen = set(idx for _, idx in heap)
        while heap:
            d, idx = heapq.heappop(heap)
            x = idx % w
            for n in ((idx - 1) if x > 0 else -1,
                      (idx + 1) if x < w - 1 else -1,
                      (idx - w) if idx >= w else -1,
                      (idx + w) if idx < last_row else -1):
                if n >= 0 and opaque[n] and labels[n] < 0 and n not in seen:
                    labels[n] = labels[idx]
                    seen.add(n)
                    heapq.heappush(heap, (d + 1.0, n))
        lab = np.array(labels, np.int32).reshape(h, w)
    if min_island > 0:
        seed_mask = np.zeros((h, w), bool)
        for pts in seed_pts:
            for x, y in pts:
                seed_mask[y, x] = True
        lab = _cleanup_islands(lab, alpha, seed_mask, min_island)
    parts = []
    for i, s in enumerate(seeds):
        mask = lab == i
        if mask.any():
            part = Part(s["name"], mask, np.zeros_like(rgba),
                        np.zeros_like(mask))
            part.bleed = s.get("bleed")
            parts.append(part)
    for i, p in enumerate(parts):
        p.order = i
    return parts


# ------------------------------------------------------------------ completion

def _shift(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift without wraparound (np.roll leaked the opposite edge in)."""
    out = np.zeros_like(m)
    ys = slice(max(0, dy), m.shape[0] + min(0, dy))
    xs = slice(max(0, dx), m.shape[1] + min(0, dx))
    yt = slice(max(0, -dy), m.shape[0] + min(0, -dy))
    xt = slice(max(0, -dx), m.shape[1] + min(0, -dx))
    out[ys, xs] = m[yt, xt]
    return out


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(px):
        m = m | _shift(m, 1, 0) | _shift(m, -1, 0) | _shift(m, 0, 1) | _shift(m, 0, -1)
    return m


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(px):
        m = m & _shift(m, 1, 0) & _shift(m, -1, 0) & _shift(m, 0, 1) & _shift(m, 0, -1)
    return m


def _shift_fill(m: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    out = np.full_like(m, fill)
    if abs(dy) >= m.shape[0] or abs(dx) >= m.shape[1]:
        return out
    ys = slice(max(0, dy), m.shape[0] + min(0, dy))
    xs = slice(max(0, dx), m.shape[1] + min(0, dx))
    yt = slice(max(0, -dy), m.shape[0] + min(0, -dy))
    xt = slice(max(0, -dx), m.shape[1] + min(0, -dx))
    out[ys, xs] = m[yt, xt]
    return out


def _nearest_source(mask: np.ndarray):
    """Nearest mask pixel (sy, sx) for every pixel, jump flooding.

    Completion reflects across the nearest boundary point, so it
    needs the nearest original pixel, not just its distance; jump
    flooding (halving steps, keep the closer candidate) is O(log n)
    vectorised passes even for a full-canvas background plate."""
    h, w = mask.shape
    sy = np.where(mask, np.arange(h, dtype=np.int32)[:, None], -1)
    sx = np.where(mask, np.arange(w, dtype=np.int32)[None, :], -1)
    yy, xx = np.mgrid[0:h, 0:w]
    step = 1
    while step * 2 < max(h, w):
        step *= 2
    while step >= 1:
        for dy, dx in ((step, 0), (-step, 0), (0, step), (0, -step),
                       (step, step), (step, -step), (-step, step),
                       (-step, -step)):
            cy = _shift_fill(sy, dy, dx, -1)
            cx = _shift_fill(sx, dy, dx, -1)
            cand = (cy - yy) ** 2 + (cx - xx) ** 2
            cur = np.where(sy >= 0, (sy - yy) ** 2 + (sx - xx) ** 2,
                           np.iinfo(np.int32).max)
            better = (cy >= 0) & (cand < cur)
            sy = np.where(better, cy, sy)
            sx = np.where(better, cx, sx)
        step //= 2
    return sy, sx


def complete_part(rgba: np.ndarray, part: Part, front_masks: list[np.ndarray],
                  bleed: int = 14, iters: int = 240) -> None:
    """Extend a part under the parts drawn in front of it (补图).

    Lifting a part out (hair off the face, collar off the body,
    character off the background) exposes painting that was never
    drawn; it has to be invented or the layer shows a hole the
    moment the front part moves in Cubism.  Pure diffusion fill
    invents it as a flat, greyish smear -- strand texture, cloth
    folds and sky gradient all wash out, and rim colours (dark
    strands on the face edge) dye the whole patch.  Instead the
    fill continues the part's own painting across the boundary:
    low-frequency shading is extrapolated along the boundary
    normal (gradient keeps its direction: forehead shading and
    sky brightening continue instead of flattening), high-
    frequency detail is reflected from inside the part (hair
    strands and folds continue under the occluder, fading with
    depth so deep fill does not clone features).  Diffusion
    remains only as fallback where reflection cannot land inside
    the part (thin parts).  Invented pixels are recorded in
    completed_mask, never passed off as originals.
    """
    layer = np.zeros_like(rgba)
    layer[part.mask] = rgba[part.mask]
    ys, xs = np.nonzero(part.mask)
    if len(xs) == 0 or not front_masks:
        part.rgba = layer
        return
    pad = bleed + 2
    y0, y1 = max(0, ys.min() - pad), min(rgba.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(rgba.shape[1], xs.max() + pad + 1)
    mask_c = part.mask[y0:y1, x0:x1]
    under = np.zeros_like(mask_c)
    for fm in front_masks:
        under |= fm[y0:y1, x0:x1]
    # Euclidean disc, not Manhattan dilation: the 4-neighbour diamond
    # left literal diamond corners of invented pixels around the face
    # (bleed 22) on real art, visible on the contact sheet
    dist_to_mask = _chamfer_distance(mask_c)
    grow_zone = (dist_to_mask <= bleed) & under & ~mask_c
    # opening removes thin spikes where the front part is hair strands:
    # without it the completed area grows comb-teeth along strand gaps.
    # But it also deletes the whole grow strip under a thin strand
    # lying *across* the part (swing art: 1510px of enclosed holes in
    # the face layer along strand lines, revealed as transparent
    # slits when the hair sways).  A grow pixel with original mask on
    # opposite sides within reach is bridging under such a strand,
    # not a spike -- a spike at the silhouette has mask on one side
    # only -- so bridging pixels survive the opening.
    def _mask_toward(dy, dx, reach=10):
        seen = np.zeros_like(mask_c)
        for k in range(1, reach + 1):
            seen |= _shift(mask_c, dy * k, dx * k)
        return seen
    bridge = grow_zone & ((_mask_toward(0, 1) & _mask_toward(0, -1))
                          | (_mask_toward(1, 0) & _mask_toward(-1, 0)))
    if bleed < max(mask_c.shape):
        grow_zone = (_dilate(_erode(grow_zone, 2), 2) | bridge) \
            & under & ~mask_c
    # detached invented islands: completion only grows under front
    # parts, so where a thin front structure (swing chain links)
    # passes *beside* a part rather than over it, the grow zone
    # under each link is an island separated from the part by sky
    # gaps -- hair_front_03 invented 1326px in 4 islands touching
    # the hair 0-2px each, body 1429px beside the lower links.
    # Those float in the layer as ghost links when the chain
    # sways.  Real occlusion completion hugs the part along a
    # border (face under bangs touches along ~1000px, body under
    # collar ~400px); an island barely touching the mask is the
    # front structure passing by, not painting hidden under it.
    if grow_zone.any():
        comp = _components(np.zeros(mask_c.shape, np.int32), grow_zone)
        ids, counts = np.unique(comp[grow_zone], return_counts=True)
        ring_touch = _dilate(mask_c, 1) & ~mask_c
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if size < 12:
                continue
            touch = int((ring_touch & (comp == cid)).sum())
            # touch scales with perimeter, not area: a ratio rule
            # would drop the background's full plate (633k px
            # touching along a ~6.5k perimeter).  Measured on the
            # swing art, real completion touches at >=1.25*sqrt(size)
            # (hair_side_l under front hair) and chain islands at
            # <=0.62*sqrt(size) (body's 760px island, touch 17)
            if touch < max(4.0, 0.9 * size ** 0.5):
                grow_zone &= comp != cid
    # full-plate completion (background) keeps the whole silhouette:
    # the opening only rounds its corners into transparent notches
    if grow_zone.any():
        src = rgba[y0:y1, x0:x1, :3].astype(np.float64).copy()
        # sources far from the part's median colour are the
        # neighbouring part bleeding into the mask edge (dark strands
        # on the face rim, pale sky on a hair rim): left as sources
        # they dye the whole invented area that colour -- the face
        # completion came out near-black under the bangs.  Pull such
        # sources almost all the way to the median (threshold 50,
        # keep 12% of the offset so some shading direction survives);
        # original pixels in the layer itself are untouched, only
        # the fill sources are de-poisoned
        med = np.median(src[mask_c], axis=0)
        dist_c = np.linalg.norm(src - med, axis=2)
        poison = mask_c & (dist_c > 50)
        if poison.any():
            src[poison] = med + (src[poison] - med) * 0.12
        # split sources into shading (masked blur) + detail, so the
        # two can continue differently across the boundary
        wgt = _box_filter(mask_c.astype(np.float32), 4)
        base = np.stack([_box_filter((src[..., c] * mask_c).astype(np.float32), 4)
                         / np.maximum(wgt, 1e-6) for c in range(3)], -1)
        detail = src - base
        fill = src.copy()
        target = grow_zone
        tys, txs = np.nonzero(target)
        sy, sx = _nearest_source(mask_c)
        qy, qx = sy[tys, txs], sx[tys, txs]
        dy = (tys - qy).astype(np.float64)
        dx = (txs - qx).astype(np.float64)
        dist = np.hypot(dy, dx)
        # reflect across the nearest boundary point, sampling at
        # most 48px inside the part: deeper fill (background plate
        # centre) stretches rim texture instead of mirroring whole
        # features across the silhouette
        scale = np.minimum(1.0, 48.0 / np.maximum(dist, 1.0))
        ry, rx = np.round(dy * scale), np.round(dx * scale)
        done = np.zeros_like(target)
        for t in (1.0, 0.7, 0.45, 0.25):
            yy = np.round(qy - ry * t).astype(int)
            xx = np.round(qx - rx * t).astype(int)
            ok = (~done[tys, txs]) & (yy >= 0) & (yy < src.shape[0]) \
                & (xx >= 0) & (xx < src.shape[1])
            if not ok.any():
                continue
            yy_c = np.clip(yy, 0, src.shape[0] - 1)
            xx_c = np.clip(xx, 0, src.shape[1] - 1)
            ok &= mask_c[yy_c, xx_c]
            if not ok.any():
                continue
            # shading extrapolated along the normal (clamped, and
            # ramped in with depth so the boundary itself stays
            # continuous), detail reflected, fading with depth
            grad = np.clip(base[qy, qx] - base[yy_c, xx_c], -36, 36)
            ramp = np.minimum(1.6, dist / 28.0)[:, None]
            fade = (1.0 / (1.0 + dist / 80.0))[:, None]
            vals = base[qy, qx] + grad * ramp + detail[yy_c, xx_c] * fade
            fill[tys[ok], txs[ok]] = vals[ok]
            done[tys[ok], txs[ok]] = True
        if (target & ~done).any():
            # diffusion fallback for the pockets reflection could
            # not reach (thin parts whose mirror lands outside)
            known = mask_c | done
            fill[~known] = 0
            for _ in range(iters):
                acc = (_shift(fill, 1, 0) + _shift(fill, -1, 0)
                       + _shift(fill, 0, 1) + _shift(fill, 0, -1))
                # astype: bool+bool stays bool in numpy, which
                # silently turned the average into a sum and blew
                # colours to white
                cnt = (_shift(known, 1, 0).astype(np.int16)
                       + _shift(known, -1, 0) + _shift(known, 0, 1)
                       + _shift(known, 0, -1))
                new = target & ~known & (cnt > 0)
                if not new.any():
                    break
                fill[new] = acc[new] / cnt[new][:, None]
                known |= new
            done = target & known
        # deep fill (background plate centre, hundreds of px from
        # the boundary) cannot reflect: clamped-depth sampling
        # stretches rim colours into radial fan wedges.  Blend it
        # toward a wide masked blur -- a smooth sky/cloth gradient
        # -- while the rim, the part a moving occluder actually
        # reveals, keeps the reflected texture
        if done.any() and dist_to_mask[done].max() > 45:
            # coarse harmonic fill: diffuse on an 8x-downsampled
            # grid (cheap, reaches the plate centre) and upsample --
            # a true smooth gradient across the silhouette, where a
            # wide blur of the fan wedges only softens the wedges
            f = 8
            hh, ww = mask_c.shape
            ph, pw = (-hh) % f, (-ww) % f
            mp = np.pad(mask_c, ((0, ph), (0, pw)))
            sp = np.pad(src * mask_c[..., None], ((0, ph), (0, pw), (0, 0)))
            ch, cw = mp.shape[0] // f, mp.shape[1] // f
            frac = mp.reshape(ch, f, cw, f).mean((1, 3))
            col = sp.reshape(ch, f, cw, f, 3).sum((1, 3)) \
                / np.maximum(frac, 1e-6)[..., None] / (f * f)
            known_c = frac > 0.25
            fill_c = np.where(known_c[..., None], col, 0.0)
            for _ in range(4 * max(ch, cw)):
                acc = (_shift(fill_c, 1, 0) + _shift(fill_c, -1, 0)
                       + _shift(fill_c, 0, 1) + _shift(fill_c, 0, -1))
                cnt = (_shift(known_c, 1, 0).astype(np.int16)
                       + _shift(known_c, -1, 0) + _shift(known_c, 0, 1)
                       + _shift(known_c, 0, -1))
                new = ~known_c & (cnt > 0)
                if not new.any():
                    break
                fill_c[new] = acc[new] / cnt[new][:, None]
                known_c |= new
            up = np.repeat(np.repeat(fill_c, f, 0), f, 1)[:hh, :ww]
            up = np.stack([_box_filter(up[..., c].astype(np.float32), f // 2)
                           for c in range(3)], -1)
            w = np.clip((dist_to_mask[done] - 35) / 70.0, 0, 0.92)[:, None]
            fill[done] = (1 - w) * fill[done] + w * up[done]
        # light smoothing only: enough to soften the reflection
        # crease at the boundary, not the old 40 Jacobi passes that
        # washed the continued texture back into a flat smear
        solid = mask_c | done
        for _ in range(6):
            cnt = (_shift(solid, 1, 0).astype(np.int16)
                   + _shift(solid, -1, 0) + _shift(solid, 0, 1)
                   + _shift(solid, 0, -1))
            avg = (_shift(fill, 1, 0) + _shift(fill, -1, 0)
                   + _shift(fill, 0, 1) + _shift(fill, 0, -1)) \
                / np.maximum(cnt, 1)[..., None]
            fill[done] = 0.65 * fill[done] + 0.35 * avg[done]
        sub = layer[y0:y1, x0:x1]
        sub[done, :3] = np.clip(fill[done], 0, 255).astype(np.uint8)
        sub[done, 3] = 255
        completed = np.zeros_like(part.mask)
        completed[y0:y1, x0:x1] = done
        part.completed_mask = completed
    part.rgba = layer

# ------------------------------------------------------------- edge refinement

def _box_filter(x: np.ndarray, r: int) -> np.ndarray:
    """Mean filter, window (2r+1)^2, edge-replicated, via integral image."""
    if r <= 0:
        return x.copy()
    xp = np.pad(x, r, mode="edge")
    s = np.zeros((xp.shape[0] + 1, xp.shape[1] + 1), np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(xp, 0), 1)
    k = 2 * r + 1
    out = (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)
    return out.astype(np.float32)


def guided_filter(guide: np.ndarray, p: np.ndarray, radius: int = 2,
                  eps: float = 0.002) -> np.ndarray:
    """Guided filter (He et al.): smooth ``p`` while snapping its edges
    to edges in ``guide``.  Both float in 0..1.  Pure numpy -- this is
    the zero-dependency edge refinement: a hard 0/1 part mask filtered
    with the painting itself as guide becomes soft alpha whose
    transition sits on the painted edge (dark hair / pale face)
    instead of stair-stepping along pixel boundaries."""
    mean_i = _box_filter(guide, radius)
    mean_p = _box_filter(p, radius)
    cov = _box_filter(guide * p, radius) - mean_i * mean_p
    var = _box_filter(guide * guide, radius) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    q = _box_filter(a, radius) * guide + _box_filter(b, radius)
    return np.clip(q, 0.0, 1.0)


def guided_filter_color(guide: np.ndarray, p: np.ndarray, radius: int = 1,
                        eps: float = 0.0004) -> np.ndarray:
    """Colour guided filter: guide is HxWx3 float 0..1, p is HxW 0..1.

    The luminance-only filter misses strand edges that differ in hue
    more than brightness (blue-black hair over blue-grey skin in
    shadow) and its radius-2 window washes 1-2px strands out.  The
    colour version fits alpha as a local linear function of all three
    channels (He et al. colour guided filter), so a thin strand whose
    colour differs from skin keeps its own alpha ridge.  Radius 1
    keeps the support at strand scale."""
    mean_i = np.stack([_box_filter(guide[..., c], radius)
                       for c in range(3)], -1)
    mean_p = _box_filter(p, radius)
    cov_ip = np.stack([_box_filter(guide[..., c] * p, radius)
                       - mean_i[..., c] * mean_p for c in range(3)], -1)
    var = np.empty(guide.shape[:2] + (3, 3), np.float32)
    for a in range(3):
        for b in range(3):
            var[..., a, b] = (_box_filter(guide[..., a] * guide[..., b], radius)
                              - mean_i[..., a] * mean_i[..., b])
    var += eps * np.eye(3, dtype=np.float32)
    acoef = np.linalg.solve(var, cov_ip[..., None])[..., 0]
    bcoef = mean_p - (acoef * mean_i).sum(-1)
    mean_a = np.stack([_box_filter(acoef[..., c], radius)
                       for c in range(3)], -1)
    q = (mean_a * guide).sum(-1) + _box_filter(bcoef, radius)
    return np.clip(q, 0.0, 1.0)


def refine_edges(rgba: np.ndarray, parts: list[Part], radius: int = 1,
                 eps: float = 0.0004, band: int = 3,
                 contrast: float = 1.15) -> list[Part]:
    """Soft-alpha edge refinement for every part, in place.

    Only a narrow band around each part's visible mask changes:
    interior original pixels keep their exact RGB and alpha, completed
    (invented occlusion) pixels keep alpha 255 so no holes open under
    front parts.  In the band, alpha comes from a guided filter of the
    mask with the source painting as guide.  Fringe pixels invented
    outside the mask get the part's own local colour (box average of
    its pixels only -- colour decontamination), never the neighbour's
    colour, so a dark hair fringe over a pale face does not halo.
    The back-most part only gains fringe, never loses alpha: softening
    its silhouette inward would reveal transparency behind everything.
    Invented fringe is recorded in ``part.edge_mask``.  ``contrast``
    narrows the guided transition.  Strand-scale tuning (colour
    guide, radius 1, band 3, eps 0.0004, contrast 1.15) replaces the
    earlier luminance radius-2/band-2/contrast-1.5 setup, which
    smoothed 1-2px hair strands into the skin."""
    guide_full = rgba[..., :3].astype(np.float32) / 255.0
    for part in parts:
        ys, xs = np.nonzero(part.mask)
        if len(xs) == 0:
            part.edge_mask = np.zeros_like(part.mask)
            continue
        pad = band + radius + 2
        y0, y1 = max(0, ys.min() - pad), min(rgba.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(rgba.shape[1], xs.max() + pad + 1)
        mask = part.mask[y0:y1, x0:x1]
        completed = part.completed_mask[y0:y1, x0:x1]
        layer = part.rgba[y0:y1, x0:x1].copy()
        q = guided_filter_color(guide_full[y0:y1, x0:x1], mask.astype(np.float32),
                          radius=radius, eps=eps)
        if contrast != 1.0:
            q = np.clip(0.5 + (q - 0.5) * contrast, 0.0, 1.0)
        band_mask = _dilate(mask, band) & ~_erode(mask, band) & ~completed
        alpha = layer[..., 3].astype(np.float32) / 255.0
        if part.order == 0 or part.name == "background":
            alpha[band_mask] = np.maximum(alpha[band_mask], q[band_mask])
        else:
            alpha[band_mask] = q[band_mask]
        fringe = band_mask & ~mask & (alpha > 0.03)
        if fringe.any():
            # own-colour estimate: average of this part's pixels only
            wgt = _box_filter(mask.astype(np.float32), band)
            src = rgba[y0:y1, x0:x1, :3].astype(np.float32)
            for c in range(3):
                own = _box_filter(src[..., c] * mask, band) / np.maximum(wgt, 1e-6)
                layer[..., c] = np.where(fringe, np.clip(own, 0, 255),
                                         layer[..., c]).astype(np.uint8)
        layer[..., 3] = np.round(alpha * 255).astype(np.uint8)
        dead = (layer[..., 3] < 8) & ~mask & ~completed
        layer[dead] = 0
        fringe &= layer[..., 3] >= 8
        part.rgba[y0:y1, x0:x1] = layer
        edge = np.zeros_like(part.mask)
        edge[y0:y1, x0:x1] = fringe
        part.edge_mask = edge
    return parts


def decompose(rgba: np.ndarray, seeds=None, bleed: int = 14,
              seed_mode: str = "grow", drop=(), edge_refine: bool = True,
              edge_radius: int = 1, live2d19: bool = False,
              **kw) -> list[Part]:
    """Segment + occlusion-complete.  ``drop`` names parts to remove
    after segmentation (e.g. a watershed ``background`` part, leaving
    a transparent character cutout); completion of the remaining
    parts still only extends under parts in front of them.
    ``live2d19`` refines coarse parts toward the 19-layer standard
    (eyes/brows left-right, brows carved from face, nose/mouth face-baked, front
    hair in 3 clusters) before completion."""
    if seeds and seed_mode == "watershed":
        parts = watershed_segment(rgba, seeds)
    elif seeds:
        parts = seed_segment(rgba, seeds,
                             **{k: v for k, v in kw.items() if k == "tol"})
    else:
        parts = auto_segment(rgba, **kw)
    if live2d19:
        from .live2d import refine_to_live2d19
        parts = refine_to_live2d19(parts, rgba)
    if drop:
        parts = [p for p in parts if p.name not in set(drop)]
    for i, p in enumerate(parts):
        p.order = i
    for i, p in enumerate(parts):
        # the background completes as a full plate under the whole
        # character, not a bleed-width rim: a rim leaves a
        # character-shaped transparent hole that any sway/turn
        # reveals.  An explicit per-part bleed still wins.
        reach = p.bleed if p.bleed is not None else (
            max(rgba.shape[:2]) if p.name == "background" else bleed)
        front = parts[i + 1:]
        if p.complete_only_under is not None:
            front = [q for q in front
                     if q.name in p.complete_only_under]
        complete_part(rgba, p, [q.mask for q in front], bleed=reach)
    if edge_refine:
        refine_edges(rgba, parts, radius=edge_radius)
    return parts


# --------------------------------------------------------------------- outputs

def manifest(parts: list[Part], size) -> dict:
    from .live2d import missing_standard_parts
    return {
        "missing_standard_parts": missing_standard_parts(parts),
        "canvas": {"width": size[0], "height": size[1]},
        "note": "completed_px are invented by reflection/diffusion fill "
                "(occlusion completion, approximation), "
                "edge_px are invented anti-alias fringe from guided-filter "
                "edge refinement, original_px are source pixels (RGB exact; "
                "alpha softened only in the edge band)",
        "parts": [{
            "name": p.name, "order_back_to_front": p.order,
            "bbox": p.bbox(), "pivot": [round(v, 1) for v in p.pivot()],
            "original_px": p.original_px, "completed_px": p.completed_px,
            "completed_pct": round(100 * p.completed_px / max(1, p.original_px + p.completed_px), 1),
            "edge_px": int(p.edge_mask.sum()) if p.edge_mask is not None else 0,
        } for p in parts],
    }


def write_pack(parts: list[Part], rgba: np.ndarray, out: Path) -> dict:
    out = Path(out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for p in parts:
        Image.fromarray(p.rgba).save(out / "parts" / f"{p.order:02d}_{p.name}.png")
    # contact sheet on checker-free dark bg
    cols = 3
    rows = (len(parts) + cols - 1) // cols
    tw, th = 340, 360
    sheet = Image.new("RGB", (cols * tw, rows * th), (32, 32, 38))
    for i, p in enumerate(parts):
        bx0, by0, bx1, by1 = p.bbox()
        tile = p.rgba[by0:by1, bx0:bx1].copy()
        tile[p.completed_mask[by0:by1, bx0:bx1], 3] = 90  # invented = translucent
        im = Image.fromarray(tile) if bx1 > bx0 and by1 > by0 else Image.fromarray(p.rgba)
        im.thumbnail((tw - 8, th - 28))
        sheet.paste(im, ((i % cols) * tw + 4, (i // cols) * th + 24), im)
        from PIL import ImageDraw
        ImageDraw.Draw(sheet).text(((i % cols) * tw + 6, (i // cols) * th + 6),
                                   f"{p.order:02d} {p.name}", fill=(255, 255, 255))
    sheet.save(out / "contact_sheet.png")
    man = manifest(parts, (rgba.shape[1], rgba.shape[0]))
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    from .live2d import parameters_config, physics_config
    (out / "parameters.json").write_text(
        json.dumps(parameters_config(parts), indent=2, ensure_ascii=False))
    (out / "character.physics3.json").write_text(
        json.dumps(physics_config(parts), indent=2, ensure_ascii=False))
    from .psd import write_psd
    write_psd(out / "character.psd", [(p.name, p.rgba) for p in parts])
    return man


def load_rgba(path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    return np.asarray(im).copy()
