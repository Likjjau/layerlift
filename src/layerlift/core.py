"""CPU-only Live2D part decomposition: segment, complete occlusions, export PSD.

No GPU, no API key, no model download.  Segmentation is classical
(colour clustering + connected components, or seeded region growing);
occlusion completion is diffusion inpainting and is always labelled as
approximate in the manifest -- completed pixels are invented, never
recovered originals.
"""
from __future__ import annotations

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
    """Connected components within equal labels (4-connectivity, union-find)."""
    h, w = label_img.shape
    parent = np.arange(h * w)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    lab = label_img.ravel()
    val = valid.ravel()
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if not val[i]:
                continue
            if x + 1 < w and val[i + 1] and lab[i + 1] == lab[i]:
                union(i, i + 1)
            if y + 1 < h and val[i + w] and lab[i + w] == lab[i]:
                union(i, i + w)
    roots = np.array([find(i) if val[i] else -1 for i in range(h * w)])
    return roots.reshape(h, w)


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
    comp = _components(label_img, alpha)
    ids, counts = np.unique(comp[alpha], return_counts=True)
    keep = ids[counts >= max(24, min_frac * alpha.sum())]
    keep = keep[np.argsort(-counts[np.isin(ids, keep)])][:max_parts]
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


# ------------------------------------------------------------------ completion

def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(px):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return m


def complete_part(rgba: np.ndarray, part: Part, front_masks: list[np.ndarray],
                  bleed: int = 14, iters: int = 240) -> None:
    """Extend a part under the parts drawn in front of it (diffusion fill).

    The grown area is invented -- an approximation so the part does not
    show a hole when it moves in Cubism.  Recorded in completed_mask.
    """
    under = np.zeros_like(part.mask)
    for fm in front_masks:
        under |= fm
    grow_zone = _dilate(part.mask, bleed) & under & ~part.mask
    layer = np.zeros_like(rgba)
    layer[part.mask] = rgba[part.mask]
    if grow_zone.any():
        known = part.mask.copy()
        fill = rgba[..., :3].astype(np.float64).copy()
        fill[~known] = 0
        target = grow_zone
        for _ in range(iters):
            acc = (np.roll(fill, 1, 0) + np.roll(fill, -1, 0)
                   + np.roll(fill, 1, 1) + np.roll(fill, -1, 1))
            cnt = (np.roll(known, 1, 0) + np.roll(known, -1, 0)
                   + np.roll(known, 1, 1) + np.roll(known, -1, 1))
            new = target & ~known & (cnt > 0)
            if not new.any():
                break
            fill[new] = acc[new] / cnt[new][:, None]
            known |= new
        done = target & known
        layer[done, :3] = np.clip(fill[done], 0, 255).astype(np.uint8)
        layer[done, 3] = 255
        part.completed_mask = done
    part.rgba = layer


def decompose(rgba: np.ndarray, seeds=None, bleed: int = 14, **kw) -> list[Part]:
    parts = seed_segment(rgba, seeds, **{k: v for k, v in kw.items() if k == "tol"}) \
        if seeds else auto_segment(rgba, **kw)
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
        im = Image.fromarray(p.rgba)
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
