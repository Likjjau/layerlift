"""CPU-only Live2D part decomposition: segment, complete occlusions, export PSD.

No GPU, no API key, no model download.  Segmentation is classical
(colour clustering + connected components, or seeded region growing);
occlusion completion is diffusion inpainting and is always labelled as
approximate in the manifest -- completed pixels are invented, never
recovered originals.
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


def watershed_segment(rgba: np.ndarray, seeds: list[dict],
                      step_cost: float = 0.25) -> list[Part]:
    """Seeded watershed: every opaque pixel is assigned to exactly one
    seed part by priority flood over the image gradient, so boundaries
    snap to the strongest colour edge between markers.

    This is the route for finished, painterly illustrations and for
    non-transparent scenes: give the background its own seed part
    (``{"name": "background", ...}``), then drop it for a transparent
    cutout or keep it as the back layer of the PSD.  Unlike region
    growing it never leaves a giant unclaimed "rest" fragment, and
    unlike colour clustering it does not shatter gradients.  Flood
    cost is cumulative (gradient + ``step_cost`` per step): strong
    edges still win, but inside a flat dark mass (hair touching a
    dark coat) the nearer marker wins instead of whichever flood
    happened to arrive first."""
    alpha = rgba[..., 3] > 16
    if not alpha.any():
        raise ValueError("image has no opaque pixels")
    h, w = alpha.shape
    img = rgba[..., :3].astype(np.float32)
    gx = np.zeros((h, w), np.float32); gy = np.zeros((h, w), np.float32)
    gx[:, :-1] = np.linalg.norm(img[:, 1:] - img[:, :-1], axis=2)
    gy[:-1] = np.linalg.norm(img[1:] - img[:-1], axis=2)
    grad = np.maximum(gx, gy).ravel().tolist()
    opaque = alpha.ravel().tolist()
    labels = [-1] * (h * w)
    dist = [float("inf")] * (h * w)
    heap = []
    for i, s in enumerate(seeds):
        placed = 0
        for x, y in s["points"]:
            if 0 <= x < w and 0 <= y < h and alpha[y, x]:
                idx = y * w + x
                labels[idx] = i
                dist[idx] = 0.0
                heapq.heappush(heap, (0.0, idx))
                placed += 1
        if not placed:
            raise ValueError(f"seed {s['name']!r} has no point on opaque pixels")
    last_row = w * (h - 1)
    while heap:
        d, idx = heapq.heappop(heap)
        if d > dist[idx]:
            continue
        li = labels[idx]; x = idx % w
        for n in ((idx - 1) if x > 0 else -1,
                  (idx + 1) if x < w - 1 else -1,
                  (idx - w) if idx >= w else -1,
                  (idx + w) if idx < last_row else -1):
            if n >= 0 and opaque[n]:
                nd = d + grad[n] + step_cost
                if nd < dist[n]:
                    dist[n] = nd
                    labels[n] = li
                    heapq.heappush(heap, (nd, n))
    lab = np.array(labels, np.int32).reshape(h, w)
    parts = []
    for i, s in enumerate(seeds):
        mask = lab == i
        if mask.any():
            parts.append(Part(s["name"], mask, np.zeros_like(rgba),
                              np.zeros_like(mask)))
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


def complete_part(rgba: np.ndarray, part: Part, front_masks: list[np.ndarray],
                  bleed: int = 14, iters: int = 240) -> None:
    """Extend a part under the parts drawn in front of it (diffusion fill).

    The grown area is invented -- an approximation so the part does not
    show a hole when it moves in Cubism.  Recorded in completed_mask.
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
    grow_zone = _dilate(mask_c, bleed) & under & ~mask_c
    # opening removes thin spikes where the front part is hair strands:
    # without it the completed area grows comb-teeth along strand gaps
    grow_zone = _dilate(_erode(grow_zone, 2), 2) & under & ~mask_c
    if grow_zone.any():
        known = mask_c.copy()
        fill = rgba[y0:y1, x0:x1, :3].astype(np.float64).copy()
        fill[~known] = 0
        target = grow_zone
        for _ in range(iters):
            acc = (_shift(fill, 1, 0) + _shift(fill, -1, 0)
                   + _shift(fill, 0, 1) + _shift(fill, 0, -1))
            # astype: bool+bool stays bool in numpy, which silently
            # turned the average into a sum and blew colours to white
            cnt = (_shift(known, 1, 0).astype(np.int16)
                   + _shift(known, -1, 0) + _shift(known, 0, 1)
                   + _shift(known, 0, -1))
            new = target & ~known & (cnt > 0)
            if not new.any():
                break
            fill[new] = acc[new] / cnt[new][:, None]
            known |= new
        done = target & known
        # smooth the invented area: raw diffusion front leaves streaks
        # along strand channels, visible as a striped halo when the
        # front part moves.  Jacobi averaging, original pixels fixed.
        solid = known  # original + completed; outside stays excluded
        for _ in range(40):
            cnt = (_shift(solid, 1, 0).astype(np.int16)
                   + _shift(solid, -1, 0) + _shift(solid, 0, 1)
                   + _shift(solid, 0, -1))
            avg = (_shift(fill, 1, 0) + _shift(fill, -1, 0)
                   + _shift(fill, 0, 1) + _shift(fill, 0, -1)) \
                / np.maximum(cnt, 1)[..., None]
            fill[done] = avg[done]
        sub = layer[y0:y1, x0:x1]
        sub[done, :3] = np.clip(fill[done], 0, 255).astype(np.uint8)
        sub[done, 3] = 255
        completed = np.zeros_like(part.mask)
        completed[y0:y1, x0:x1] = done
        part.completed_mask = completed
    part.rgba = layer

def decompose(rgba: np.ndarray, seeds=None, bleed: int = 14,
              seed_mode: str = "grow", drop=(), **kw) -> list[Part]:
    """Segment + occlusion-complete.  ``drop`` names parts to remove
    after segmentation (e.g. a watershed ``background`` part, leaving
    a transparent character cutout); completion of the remaining
    parts still only extends under parts in front of them."""
    if seeds and seed_mode == "watershed":
        parts = watershed_segment(rgba, seeds)
    elif seeds:
        parts = seed_segment(rgba, seeds,
                             **{k: v for k, v in kw.items() if k == "tol"})
    else:
        parts = auto_segment(rgba, **kw)
    if drop:
        parts = [p for p in parts if p.name not in set(drop)]
    for i, p in enumerate(parts):
        p.order = i
    for i, p in enumerate(parts):
        complete_part(rgba, p, [q.mask for q in parts[i + 1:]], bleed=bleed)
    return parts


# --------------------------------------------------------------------- outputs

def manifest(parts: list[Part], size) -> dict:
    return {
        "canvas": {"width": size[0], "height": size[1]},
        "note": "completed_px are invented by diffusion fill (approximation), "
                "original_px are untouched source pixels",
        "parts": [{
            "name": p.name, "order_back_to_front": p.order,
            "bbox": p.bbox(), "pivot": [round(v, 1) for v in p.pivot()],
            "original_px": p.original_px, "completed_px": p.completed_px,
            "completed_pct": round(100 * p.completed_px / max(1, p.original_px + p.completed_px), 1),
        } for p in parts],
    }


def write_pack(parts: list[Part], rgba: np.ndarray, out: Path) -> dict:
    out = Path(out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for p in parts:
        Image.fromarray(p.rgba).save(out / "parts" / f"{p.order:02d}_{p.name}.png")
    # contact sheet on checker-free dark bg
    cols = 4
    rows = (len(parts) + cols - 1) // cols
    tw, th = 220, 220
    sheet = Image.new("RGB", (cols * tw, rows * th), (32, 32, 38))
    for i, p in enumerate(parts):
        bx0, by0, bx1, by1 = p.bbox()
        im = Image.fromarray(p.rgba[by0:by1, bx0:bx1]) if bx1 > bx0 and by1 > by0 else Image.fromarray(p.rgba)
        im.thumbnail((tw - 8, th - 8))
        sheet.paste(im, ((i % cols) * tw + 4, (i // cols) * th + 4), im)
    sheet.save(out / "contact_sheet.png")
    man = manifest(parts, (rgba.shape[1], rgba.shape[0]))
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    from .psd import write_psd
    write_psd(out / "character.psd", [(p.name, p.rgba) for p in parts])
    return man


def load_rgba(path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    return np.asarray(im).copy()
