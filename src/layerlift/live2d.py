"""Live2D 19-layer standard: seed template, coarse-part refinement,
parameter plan and physics3 draft generation.

This is the production-standard layer from the live2d-professional-studio
workflow (Phase B/E, physics): half-body minimum ~19 layers back-to-front,
character's own left/right naming (screen-left eye is ``eye_r``), the
standard Cubism parameter set, and separate physics groups per hair mass.

Honesty boundary, same as the rest of layerlift: this module splits parts
and writes *plans/drafts*.  ArtMesh, deformer keyforms, rigging and .moc3
export are Cubism Editor work -- parameters.json says so, and the
physics3.json is an unverified draft until imported and tuned in Cubism.
Carved brow/nose/mouth patches are reassigned original pixels (skin where
the feature is too faint to segment), never recovered artwork.
"""
from __future__ import annotations

import numpy as np

# back-to-front half-body minimum.  ``accessory`` is the generic slot for
# chains/ribbons/ornaments (rename it in seeds when you know what it is).
LIVE2D19_PARTS = (
    "background", "hair_back", "skirt", "body", "collar", "face",
    "eye_r", "eye_l", "brow_r", "brow_l", "nose",
    "mouth_upper", "mouth_lower",
    "hair_side_r", "hair_side_l",
    "hair_front_01", "hair_front_02", "hair_front_03",
    "accessory",
)

_ALIASES = {"dress": "body", "topwear": "body", "bottomwear": "skirt",
            "chain": "accessory", "rest": "accessory"}

# Phase E standard parameters: (id, min, max, default)
STANDARD_PARAMETERS = (
    ("ParamAngleX", -30, 30, 0), ("ParamAngleY", -30, 30, 0),
    ("ParamAngleZ", -30, 30, 0),
    ("ParamBodyAngleX", -10, 10, 0), ("ParamBodyAngleY", -10, 10, 0),
    ("ParamBodyAngleZ", -10, 10, 0),
    ("ParamEyeLOpen", 0, 1, 1), ("ParamEyeROpen", 0, 1, 1),
    ("ParamEyeBallX", -1, 1, 0), ("ParamEyeBallY", -1, 1, 0),
    ("ParamBrowLY", -1, 1, 0), ("ParamBrowRY", -1, 1, 0),
    ("ParamBrowLAngle", -1, 1, 0), ("ParamBrowRAngle", -1, 1, 0),
    ("ParamMouthOpenY", 0, 1, 0), ("ParamMouthForm", -1, 1, 0),
    ("ParamBreath", 0, 1, 0), ("ParamShoulderY", -1, 1, 0),
    ("ParamHairFront", -1, 1, 0), ("ParamHairSide", -1, 1, 0),
    ("ParamHairBack", -1, 1, 0),
)

# eye detail sub-layers, back-to-front inside the eye_r/eye_l slot:
# white (clipping base) -> iris (clipped to white in Cubism) ->
# upper lash (drags down to the lower line on blink) -> lower lash.
EYE_DETAIL_SUFFIXES = ("white", "iris", "lash_upper", "lash_lower")

# which parameters each part is expected to be keyformed against in Cubism
_PART_BINDINGS = {
    "eye_r": ["ParamEyeROpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
    "eye_l": ["ParamEyeLOpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
    "eye_r_white": ["ParamEyeROpen", "ParamAngleX", "ParamAngleY"],
    "eye_l_white": ["ParamEyeLOpen", "ParamAngleX", "ParamAngleY"],
    "eye_r_iris": ["ParamEyeROpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
    "eye_l_iris": ["ParamEyeLOpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
    "eye_r_lash_upper": ["ParamEyeROpen", "ParamAngleX", "ParamAngleY"],
    "eye_l_lash_upper": ["ParamEyeLOpen", "ParamAngleX", "ParamAngleY"],
    "eye_r_lash_lower": ["ParamEyeROpen", "ParamAngleX", "ParamAngleY"],
    "eye_l_lash_lower": ["ParamEyeLOpen", "ParamAngleX", "ParamAngleY"],
    "brow_r": ["ParamBrowRY", "ParamBrowRAngle", "ParamAngleX", "ParamAngleY"],
    "brow_l": ["ParamBrowLY", "ParamBrowLAngle", "ParamAngleX", "ParamAngleY"],
    "mouth_upper": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "mouth_lower": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "face": ["ParamAngleX", "ParamAngleY", "ParamAngleZ"],
    "nose": ["ParamAngleX", "ParamAngleY"],
    "hair_front": ["ParamHairFront", "ParamAngleX", "ParamAngleZ"],
    "hair_side": ["ParamHairSide", "ParamAngleX", "ParamAngleZ"],
    "hair_back": ["ParamHairBack", "ParamAngleX", "ParamAngleZ"],
    "body": ["ParamBodyAngleX", "ParamBodyAngleY", "ParamBodyAngleZ", "ParamBreath"],
    "skirt": ["ParamBodyAngleX", "ParamBodyAngleZ"],
    "collar": ["ParamBodyAngleX", "ParamBreath"],
    "accessory": ["ParamBodyAngleX", "ParamAngleX"],
}


def _bindings_for(name: str) -> list[str]:
    for prefix, params in _PART_BINDINGS.items():
        if name == prefix or name.startswith(prefix + "_"):
            return list(params)
    return ["ParamAngleX", "ParamAngleY"] if name != "background" else []


# ------------------------------------------------------------- seed template

def seed_template(width: int, height: int, face_box=None,
                  include_background: bool = True) -> list[dict]:
    """19-part watershed seed template anchored on a face box.

    ``face_box`` is [x0, y0, x1, y1] around the face (forehead to chin,
    cheek to cheek); default assumes a centred half-body portrait.
    Facial seeds are placed by anatomy fractions of that box (brows
    ~0.20, eyes ~0.34, nose ~0.62, mouth ~0.80 of face height;
    character-right eye at 0.22 of face width -- screen left).
    Thin features get strokes + radius so they cannot swallow the face.
    This is a starting template: dump it with --template-out, nudge the
    points onto the actual features, then run with --seeds.  On a
    transparent cutout pass include_background=False (background and
    accessory seeds would land on transparency)."""
    if face_box is None:
        face_box = [0.36 * width, 0.10 * height, 0.64 * width, 0.40 * height]
    fx0, fy0, fx1, fy1 = [float(v) for v in face_box]
    fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
    cx = (fx0 + fx1) / 2

    def P(x, y):
        return [int(min(width - 1, max(0, round(x)))),
                int(min(height - 1, max(0, round(y))))]

    def F(u, v):  # face-box fraction -> pixel
        return P(fx0 + u * fw, fy0 + v * fh)

    def eye(u):
        return {"points": [F(u, 0.34)], "bleed": 8,
                "radius": max(18, int(0.20 * fw)),
                "strokes": [[F(u - 0.11, 0.33), F(u, 0.31), F(u + 0.11, 0.33)]]}

    def brow(u):
        return {"points": [F(u, 0.20)], "bleed": 4,
                "radius": max(12, int(0.10 * fw)),
                "strokes": [[F(u - 0.11, 0.21), F(u, 0.18), F(u + 0.11, 0.21)]]}

    seeds = []
    if include_background:
        seeds.append({"name": "background", "points": [
            P(0.03 * width, 0.03 * height), P(0.97 * width, 0.03 * height),
            P(0.03 * width, 0.97 * height), P(0.97 * width, 0.97 * height),
            P(0.5 * width, 0.02 * height), P(0.02 * width, 0.5 * height),
            P(0.98 * width, 0.5 * height)]})
    seeds += [
        {"name": "hair_back", "bleed": 30, "radius": max(40, int(0.34 * fw)),
         "points": [F(-0.08, 0.55), F(1.08, 0.55)],
         "strokes": [[F(-0.08, 0.30), F(-0.05, 0.90)],
                     [F(1.08, 0.30), F(1.05, 0.90)]]},
        {"name": "skirt", "radius": max(40, int(0.20 * width)), "points": [
            P(cx - 0.16 * width, 0.93 * height), P(cx + 0.16 * width, 0.93 * height)]},
        {"name": "body", "radius": max(40, int(0.24 * width)), "points": [
            P(cx - 0.10 * width, min(0.72 * height, fy1 + 0.55 * fh)),
            P(cx + 0.10 * width, min(0.72 * height, fy1 + 0.55 * fh)),
            P(cx, min(0.82 * height, fy1 + 0.85 * fh))]},
        {"name": "collar", "points": [P(cx, fy1 + 0.10 * fh)]},
        {"name": "face", "bleed": 22, "points": [
            F(0.5, 0.52), F(0.16, 0.62), F(0.84, 0.62), F(0.5, 0.95),
            F(0.08, 0.40), F(0.92, 0.40)]},
        {"name": "eye_r", **eye(0.22)},
        {"name": "eye_l", **eye(0.78)},
        {"name": "brow_r", **brow(0.22)},
        {"name": "brow_l", **brow(0.78)},
        {"name": "nose", "points": [F(0.5, 0.62)], "bleed": 4,
         "radius": max(10, int(0.09 * fw))},
        {"name": "mouth_upper", "points": [F(0.5, 0.80)], "bleed": 4,
         "radius": max(10, int(0.085 * fw)),
         "strokes": [[F(0.42, 0.81), F(0.5, 0.79), F(0.58, 0.81)]]},
        {"name": "mouth_lower", "points": [F(0.5, 0.87)], "bleed": 4,
         "radius": max(10, int(0.085 * fw)),
         "strokes": [[F(0.42, 0.87), F(0.5, 0.89), F(0.58, 0.87)]]},
        # one point only: a second low point often lands on pale
        # background between strands and poisons the colour model
        {"name": "hair_side_r", "radius": max(30, int(0.26 * fw)),
         "points": [F(-0.05, 0.35)],
         "strokes": [[F(-0.05, 0.25), F(-0.03, 0.85)]]},
        {"name": "hair_side_l", "radius": max(30, int(0.26 * fw)),
         "points": [F(1.05, 0.35)],
         "strokes": [[F(1.05, 0.25), F(1.03, 0.85)]]},
        {"name": "hair_front_01", "points": [F(0.18, 0.02), F(0.14, 0.16)]},
        {"name": "hair_front_02", "points": [F(0.50, -0.02), F(0.50, 0.12)]},
        {"name": "hair_front_03", "points": [F(0.82, 0.02), F(0.86, 0.16)]},
    ]
    if include_background:
        # accessory = swing chain / rope slot: a long diagonal stroke
        # down the right side, not one point -- a single seed only
        # claimed the top chain segment on real art (radius disc).
        # Off-colour stroke pixels (sky between links) start with a
        # colour penalty in the watershed, so the stroke fences the
        # chain without swallowing the sky wedge.  Nudge via
        # --template-out when the accessory sits elsewhere.
        seeds.append({"name": "accessory",
                      "points": [P(0.92 * width, 0.10 * height)],
                      "radius": max(24, int(0.055 * width)),
                      "strokes": [[P(0.935 * width, 0.02 * height),
                                   P(0.905 * width, 0.20 * height),
                                   P(0.875 * width, 0.36 * height),
                                   P(0.845 * width, 0.50 * height)]]})
    return seeds


# ------------------------------------------------- coarse -> 19 refinement

def _split_lr(mask: np.ndarray):
    """Split a combined eyes/brows mask into screen-left / screen-right
    halves at the widest low-occupancy column gap near the centre."""
    cols = mask.sum(0)
    xs = np.nonzero(cols)[0]
    if len(xs) == 0:
        return mask, np.zeros_like(mask)
    lo, hi = xs.min(), xs.max()
    mid = (lo + hi) / 2
    window = cols[lo:hi + 1]
    # prefer a real gap (zero columns) closest to centre
    zeros = np.nonzero(window == 0)[0]
    if len(zeros):
        cut = lo + zeros[np.argmin(np.abs(lo + zeros - mid))]
    else:
        cut = int(mid)
    left = mask.copy(); left[:, cut:] = False
    right = mask.copy(); right[:, :cut] = False
    return left, right


def _split_clusters(mask: np.ndarray, n: int = 3):
    """Split front hair into n strand clusters by x-quantiles of its
    pixels (screen-left to right), so each cluster can take its own
    physics lag instead of swinging as one board."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [mask]
    cuts = np.quantile(xs, np.linspace(0, 1, n + 1)[1:-1])
    out, prev = [], -1
    for cut in list(cuts) + [xs.max() + 1]:
        m = mask.copy()
        m[:, :prev + 1] = False
        m[:, int(cut):] = False
        if m.any():
            out.append(m)
        prev = int(cut) - 1
    return out or [mask]


def _carve(mask: np.ndarray, box) -> np.ndarray:
    """Intersect mask with a relative box (u0,v0,u1,v1 of mask bbox)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros_like(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    u0, v0, u1, v1 = box
    out = np.zeros_like(mask)
    xa, xb = int(x0 + u0 * (x1 - x0)), int(x0 + u1 * (x1 - x0)) + 1
    ya, yb = int(y0 + v0 * (y1 - y0)), int(y0 + v1 * (y1 - y0)) + 1
    out[ya:yb, xa:xb] = mask[ya:yb, xa:xb]
    return out


def _clean_face_features(by_name, rgba):
    """Trim brow/nose/mouth skin patches to the painted feature line
    and move stray hair strands out of the face layer.

    Watershed/carve feature parts are geometric patches: on faint
    features (mouth in shadow) they come out as skin-coloured blobs,
    useless as a lip-sync layer and visible as a patch when the
    mouth opens.  Keep only pixels that are dark against the skin
    (absolute luminance well under the face median, or locally dark
    vs a radius-9 neighbourhood -- a painted line), dilated 2px so
    the layer has body; the trimmed skin returns to ``face``.  If
    almost nothing is dark (feature truly invisible) the patch is
    kept as-is: an honest skin patch to paint over in Cubism beats
    an empty layer.  Face pixels that are locally dark thin lines
    (local contrast, not smooth jaw shadow) are hair strands baked
    into the face; they move to the front-hair cluster over their
    x-third of the face, and face completion then invents skin
    under them -- the professional rule that the face base must be
    clean or movement reveals ghost strands.  No pixel is lost:
    every reassignment is a move between parts."""
    from .core import _box_filter, _dilate
    face = by_name.get("face")
    if face is None or not face.mask.any():
        return
    lum = rgba[..., :3].astype(np.float32).mean(2)
    local = _box_filter(lum, 9)
    skin_med = float(np.median(lum[face.mask]))
    dark = (lum < skin_med - 22) | (local - lum > 20)
    for name in ("brow_r", "brow_l", "nose", "mouth_upper", "mouth_lower"):
        part = by_name.get(name)
        if part is None or not part.mask.any():
            continue
        keep = _dilate(part.mask & dark, 2) & part.mask
        # a keep-set under ~8% of the patch is a stray strand crossing
        # the patch, not the feature (mouth in shadow: the only dark
        # pixels were a hair strand) -- keep the honest skin patch
        if keep.sum() >= max(30, 0.08 * part.mask.sum()) \
                and keep.sum() < part.mask.sum():
            face.mask |= part.mask & ~keep
            part.mask = keep
    # accessory (chain) sky band: the template stroke sits beside the
    # real chain, so the flood claims a pale sky strip along it
    # (41% of the accessory was sky-bright on real art).  Pixels far
    # brighter than the part median AND far from its darker core are
    # sky, not links -- highlights inside links hug the core.  They
    # return to background.  A uniformly pale accessory (ribbon) has
    # no dark core and is left alone.
    acc = by_name.get("accessory")
    bg = by_name.get("background")
    if acc is not None and bg is not None and acc.mask.sum() > 200:
        from .core import _chamfer_distance
        med = float(np.median(lum[acc.mask]))
        core = acc.mask & (lum < med + 15)
        if core.sum() > 0.2 * acc.mask.sum():
            sky = acc.mask & (lum > med + 50) & (_chamfer_distance(core) > 3)
            if 0 < sky.sum() < 0.4 * acc.mask.sum():
                bg.mask |= sky
                acc.mask &= ~sky
    # stray strands in the face -> front hair cluster by x-third
    strands = face.mask & (local - lum > 12) & (lum < skin_med - 12)
    if strands.sum() < 30:
        return
    clusters = [by_name.get(f"hair_front_{i:02d}") for i in (1, 2, 3)]
    if not any(clusters):
        clusters = [by_name.get("hair_front")]
    if not any(clusters):
        return
    ys, xs = np.nonzero(face.mask)
    x0, x1 = xs.min(), xs.max()
    for i, cluster in enumerate(clusters):
        if cluster is None:
            continue
        lo = x0 + (x1 - x0) * i / len(clusters)
        hi = x0 + (x1 - x0) * (i + 1) / len(clusters)
        cols = np.arange(lum.shape[1])[None, :]
        take = strands & (cols >= lo) & (cols < hi if i < len(clusters) - 1
                                         else cols <= hi)
        if take.any():
            cluster.mask |= take
            face.mask &= ~take


def _split_eye_detail(mask: np.ndarray, rgba: np.ndarray):
    """Split one eye mask into white / iris / lash_upper / lash_lower.

    A whole-eye layer can only squash into a muddy blink; the Cubism
    blink keyform needs the upper lash to travel down over a clipped
    iris.  Classification is relative to the eye itself, because on
    shadowed painterly art the "white" is dark blue-grey (swing
    illustration: eye luminance p5-p95 = 18-59, no white at all):
    dark or locally-dark line pixels in the top/bottom bands are
    lashes (dilated 1px so the layer has body), the brightest ~18%
    of the rest is white/highlight, everything between is iris.
    White then gets occlusion completion under iris+lash, inventing
    the shadowed eye-white shape the iris clips against -- labelled
    completed, never recovered.  A near-flat eye (solid colour,
    luminance spread < 18) has nothing separable: returns iris only
    rather than inventing a fake white band.  Every pixel lands in
    exactly one sub-layer."""
    from .core import _box_filter, _dilate
    if mask.sum() < 80:
        return {"iris": mask}
    lum = rgba[..., :3].astype(np.float32).mean(2)
    sat = rgba[..., :3].max(2).astype(np.float32) \
        - rgba[..., :3].min(2).astype(np.float32)
    p5, p35, p65, p82, p95 = np.percentile(lum[mask], [5, 35, 65, 82, 95])
    if p95 - p5 < 18:
        return {"iris": mask}
    ys, _ = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max()
    v = (np.arange(mask.shape[0])[:, None] - y0) / max(1, y1 - y0)
    local = _box_filter(lum, 5)
    line = mask & ((lum <= p35) | (local - lum > 10))
    lash_upper = _dilate(line & (v < 0.36), 1) & mask & (v < 0.45)
    lash_lower = _dilate(line & (v > 0.72), 1) & mask & (v > 0.62) \
        & ~lash_upper
    rest = mask & ~lash_upper & ~lash_lower
    # brightest slice, plus genuinely low-saturation bright pixels
    # (painted eye-white on clean art is near-neutral; skin/iris are
    # saturated, shadowed "white" falls back to the percentile rule)
    white = rest & ((lum >= p82) | ((sat < 28) & (lum >= p65)))
    iris = rest & ~white
    out = {"white": white, "iris": iris,
           "lash_upper": lash_upper, "lash_lower": lash_lower}
    # a sub-layer under 2% of the eye is noise, not a layer: fold it
    # into iris (white) / the neighbouring lash, keep the partition
    total = mask.sum()
    if out["white"].sum() < 0.02 * total:
        out["iris"] |= out.pop("white")
    if out["lash_lower"].sum() < 0.02 * total:
        out["iris"] |= out.pop("lash_lower")
    if out["lash_upper"].sum() < 0.02 * total:
        out["iris"] |= out.pop("lash_upper")
    return {k: m for k, m in out.items() if m.any()}


def refine_to_live2d19(parts, rgba=None):
    """Refine coarse parts (auto or few-seed) toward the 19-layer
    standard, before occlusion completion: eyes/brows split left/right
    (character's own: screen-left = _r), brow/nose/mouth carved from
    the face by anatomy fractions when absent, front hair split into
    3 strand clusters, side hair taken from hair_back's outer strips,
    collar from the body's top strip.  Carved patches are reassigned
    original pixels -- where the painted feature is too faint they are
    skin patches to paint over in Cubism, not recovered features.
    Parts already at the standard pass through; unknown parts are
    kept.  Returns parts reordered back-to-front per LIVE2D19_PARTS."""
    from .core import Part
    by_name = {}
    for p in parts:
        name = _ALIASES.get(p.name, p.name)
        if name in by_name:  # merge duplicates under one standard name
            by_name[name].mask |= p.mask
        else:
            p.name = name
            by_name[name] = p

    def add(name, mask, bleed=None):
        if mask is not None and mask.any() and name not in by_name:
            part = Part(name, mask, np.zeros(mask.shape + (4,), np.uint8),
                        np.zeros_like(mask))
            part.bleed = bleed
            by_name[name] = part
            return part
        return by_name.get(name)

    # combined eyes/brows -> character left/right
    for combined, r_name, l_name in (("eyes", "eye_r", "eye_l"),
                                     ("brows", "brow_r", "brow_l")):
        if combined in by_name and r_name not in by_name:
            left, right = _split_lr(by_name.pop(combined).mask)
            add(r_name, left, bleed=8)
            add(l_name, right, bleed=8)
    # front hair -> 3 strand clusters
    if "hair_front" in by_name and "hair_front_01" not in by_name:
        clusters = _split_clusters(by_name.pop("hair_front").mask, 3)
        for i, m in enumerate(clusters, 1):
            add(f"hair_front_{i:02d}", m)
    face = by_name.get("face")
    if face is not None:
        # carve facial features the coarse split baked into the face;
        # face layer must end clean or blinking shows ghost eyes
        carves = [("brow_r", (0.06, 0.10, 0.44, 0.30)),
                  ("brow_l", (0.56, 0.10, 0.94, 0.30)),
                  ("nose", (0.40, 0.48, 0.60, 0.72)),
                  ("mouth_upper", (0.36, 0.74, 0.64, 0.86)),
                  ("mouth_lower", (0.36, 0.86, 0.64, 0.98))]
        for name, box in carves:
            if name not in by_name:
                patch = _carve(face.mask, box)
                if patch.any():
                    face.mask = face.mask & ~patch
                    add(name, patch, bleed=4)
    # side hair from hair_back outer strips (outside the face span)
    if "hair_side_r" not in by_name and "hair_back" in by_name and face is not None:
        hb = by_name["hair_back"]
        fx0, _, fx1, _ = face.bbox()
        left = hb.mask.copy(); left[:, fx0:] = False
        right = hb.mask.copy(); right[:, :fx1] = False
        if left.any() and right.any():
            hb.mask = hb.mask & ~left & ~right
            add("hair_side_r", left)
            add("hair_side_l", right)
    # collar from body top strip
    if "collar" not in by_name and "body" in by_name:
        body = by_name["body"]
        patch = _carve(body.mask, (0.25, 0.0, 0.75, 0.14))
        if patch.any() and patch.sum() < body.mask.sum():
            body.mask = body.mask & ~patch
            add("collar", patch)
    if rgba is not None:
        _clean_face_features(by_name, rgba)
        # eye detail: white/iris/lash sub-layers inside the eye slot,
        # so a blink keyform (lash travels, iris clipped to white) is
        # possible at all.  White bleeds under iris+lash (invented
        # shadowed eye-white), iris bleeds a little under the lashes.
        for eye in ("eye_r", "eye_l"):
            part = by_name.get(eye)
            if part is None or not part.mask.any():
                continue
            # reclaim painted eye-white the watershed gave to face
            # (eye seed sits on the iris, white is nearer skin colour):
            # low-saturation bright face pixels hugging the eye mask.
            # Shadowed art has saturated skin, so nothing is stolen.
            face_part = by_name.get("face")
            if face_part is not None and face_part.mask.any():
                from .core import _chamfer_distance
                lum = rgba[..., :3].astype(np.float32).mean(2)
                sat = rgba[..., :3].max(2).astype(np.float32) \
                    - rgba[..., :3].min(2).astype(np.float32)
                ys = np.nonzero(part.mask)[0]
                reach = max(6.0, 0.6 * (ys.max() - ys.min()))
                skin_med = float(np.median(lum[face_part.mask]))
                reclaim = face_part.mask & (sat < 28) \
                    & (lum > skin_med) \
                    & (_chamfer_distance(part.mask) <= reach)
                if reclaim.any():
                    face_part.mask &= ~reclaim
                    part.mask |= reclaim
            subs = _split_eye_detail(part.mask, rgba)
            if len(subs) == 1 and "iris" in subs:
                part.name = f"{eye}_iris"
                by_name[part.name] = by_name.pop(eye)
                continue
            del by_name[eye]
            for suffix, mask in subs.items():
                bleed = {"white": 10, "iris": 6}.get(suffix, 3)
                add(f"{eye}_{suffix}", mask, bleed=bleed)
    order = {name: i for i, name in enumerate(LIVE2D19_PARTS)}

    def sort_key(p):
        for eye in ("eye_r", "eye_l"):
            if p.name.startswith(eye + "_"):
                suffix = p.name[len(eye) + 1:]
                sub = EYE_DETAIL_SUFFIXES.index(suffix) \
                    if suffix in EYE_DETAIL_SUFFIXES else 9
                return (order[eye], sub, p.name)
        return (order.get(p.name, len(order)), 0, p.name)

    out = sorted(by_name.values(), key=sort_key)
    out = [p for p in out if p.mask.any()]
    for i, p in enumerate(out):
        p.order = i
    return out


def missing_standard_parts(parts) -> list[str]:
    have = {p.name for p in parts}
    # an eye slot split into white/iris/lash sub-layers is present
    return [n for n in LIVE2D19_PARTS if n not in have
            and not any(h.startswith(n + "_") for h in have)]


# ------------------------------------------------------------ blink demo

def _warp_eye_layer(layer: np.ndarray, dy: float, scale_y: float,
                    anchor_y: float) -> np.ndarray:
    """Nearest-neighbour vertical warp of one eye sub-layer: rows are
    scaled about ``anchor_y`` (the lower lash line) and shifted by dy.
    Only the layer bbox is touched."""
    alpha = layer[..., 3]
    ys, xs = np.nonzero(alpha > 0)
    if len(ys) == 0 or (abs(dy) < 0.5 and abs(scale_y - 1) < 0.01):
        return layer
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = np.zeros_like(layer)
    rows = np.arange(y0, y1)
    src = np.round(anchor_y + (rows - dy - anchor_y)
                   / max(scale_y, 0.02)).astype(int)
    ok = (src >= y0) & (src < y1)
    out[rows[ok], x0:x1] = layer[src[ok], x0:x1]
    return out


def render_blink(parts, openness: float = 1.0) -> np.ndarray:
    """Composite the pack at a blink openness (1 open, 0 closed).

    Approximation of the Cubism ParamEye*Open keyform, for checking
    the split before rigging: white+iris squash vertically toward
    the lower lash line, the upper lash travels down to meet it
    (that travelling line is the closed-eye arc -- invented motion,
    the arc itself is the painted upper lash), lower lash lifts a
    little.  A whole eye_r/eye_l layer (no detail split) squashes
    as one muddy block, which is exactly what the split avoids.
    Everything else is static.  Returns RGBA uint8."""
    openness = float(min(1.0, max(0.0, openness)))
    h, w = parts[0].rgba.shape[:2]
    canvas = np.zeros((h, w, 4), np.float32)
    # per-eye geometry from the sub-layers present
    eye_geo = {}
    for eye in ("eye_r", "eye_l"):
        subs = [p for p in parts if p.name == eye
                or p.name.startswith(eye + "_")]
        if not subs:
            continue
        ys = np.concatenate([np.nonzero(p.mask)[0] for p in subs
                             if p.mask.any()])
        if len(ys):
            eye_geo[eye] = (ys.min(), ys.max())
    for p in parts:
        layer = p.rgba
        for eye, (top, bottom) in eye_geo.items():
            if p.name != eye and not p.name.startswith(eye + "_"):
                continue
            height = max(1, bottom - top)
            anchor = bottom - 0.08 * height   # lower lash line
            if p.name.endswith("_lash_upper"):
                ys = np.nonzero(p.mask)[0]
                centroid = ys.mean() if len(ys) else top
                layer = _warp_eye_layer(
                    layer, (1 - openness) * (anchor - centroid), 1.0, anchor)
            elif p.name.endswith("_lash_lower"):
                layer = _warp_eye_layer(
                    layer, -(1 - openness) * 0.06 * height, 1.0, anchor)
            else:  # white / iris / whole eye: squash to the anchor
                layer = _warp_eye_layer(layer, 0.0, max(openness, 0.02),
                                        anchor)
            break
        a = layer[..., 3:4].astype(np.float32) / 255.0
        canvas[..., :3] = layer[..., :3] * a + canvas[..., :3] * (1 - a)
        canvas[..., 3:4] = a * 255 + canvas[..., 3:4] * (1 - a)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def write_blink_gif(parts, out_path, max_width: int = 640) -> list[float]:
    """Blink cycle GIF: close fast, open slower (0.08-0.15s close,
    0.15-0.25s open per the standard notes), hold closed briefly.
    Demo only -- real blink is the Cubism keyform + EyeBlink group."""
    from PIL import Image
    seq = [(1.0, 700), (0.7, 45), (0.4, 45), (0.15, 45), (0.0, 140),
           (0.25, 60), (0.55, 60), (0.85, 60), (1.0, 900)]
    frames = []
    for openness, _ in seq:
        im = Image.fromarray(render_blink(parts, openness))
        if im.width > max_width:
            im = im.resize((max_width,
                            int(im.height * max_width / im.width)),
                           Image.LANCZOS)
        frames.append(im.convert("RGB"))
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=[d for _, d in seq], loop=0)
    return [o for o, _ in seq]


# ------------------------------------------- parameter / physics generation

def parameters_config(parts) -> dict:
    """Standard parameter plan + deformer hierarchy + per-part bindings.
    A plan only: keyforms are built manually in Cubism Editor."""
    names = [p.name for p in parts]
    def pick(*prefixes):
        return [n for n in names if any(n == p or n.startswith(p + "_")
                                        for p in prefixes)]
    head = pick("face", "eye", "brow", "nose", "mouth")
    hair = pick("hair_front", "hair_side", "hair_back")
    body = [n for n in names if n not in head + hair + ["background"]]
    return {
        "note": "Parameter plan only; ArtMesh, deformer keyforms and "
                "rigging must be built manually in Cubism Editor. "
                "No .moc3 exists. Left/right is the character's own.",
        "parameters": [{"id": pid, "min": lo, "max": hi, "default": d}
                       for pid, lo, hi, d in STANDARD_PARAMETERS],
        "deformer_hierarchy": {"Root": {
            "BodyRotation": body,
            "HeadRotation": head + [{"HairRotation": hair}],
        }},
        "part_bindings": {n: _bindings_for(n) for n in names},
        "blink_plan": {
            "eye_blink_group": ["ParamEyeLOpen", "ParamEyeROpen"],
            "clipping": {f"{e}_iris": f"{e}_white" for e in ("eye_r", "eye_l")
                         if f"{e}_iris" in names and f"{e}_white" in names},
            "keyform": "ParamEye*Open 1->0: upper lash drags down to the "
                       "lower lash line (closed arc = painted upper lash, "
                       "inner-low/outer-pointed, not a straight line), "
                       "white+iris squash under it, lower lash lifts "
                       "slightly, brows do not move. Verify 0.25/0.5/0.75 "
                       "intermediates, not just the ends. PSD clipping "
                       "does not import: set Clipping ID in Cubism. "
                       "Close 0.08-0.15s, open 0.15-0.25s.",
            "detail_split": {e: [n for n in names if n.startswith(e + "_")]
                             for e in ("eye_r", "eye_l")},
        },
        "missing_standard_parts": missing_standard_parts(parts),
        "qa_unverified": ["face X/Y/Z keyforms", "blink/mouth keyforms",
                          "physics tuning in Cubism", "moc3 export",
                          "runtime loading"],
    }


# (group id, output param, part prefixes, pendulum length, mobility, delay)
_PHYSICS_GROUPS = (
    ("PhysicsHairFront", "ParamHairFront", ("hair_front",), 10, 0.50, 2.5),
    ("PhysicsHairSide", "ParamHairSide", ("hair_side",), 14, 0.45, 2.2),
    ("PhysicsHairBack", "ParamHairBack", ("hair_back",), 18, 0.40, 2.0),
    ("PhysicsAccessory", "ParamHairSide", ("accessory",), 12, 0.35, 1.8),
)


def physics_config(parts) -> dict:
    """physics3.json draft: one pendulum group per hair mass present
    (front lighter/faster, back longer/heavier -- never identical
    settings), driven by head/body angle.  Draft structure only;
    import and tune in Cubism, unverified in any runtime."""
    names = {p.name for p in parts}
    settings = []
    for gid, out_param, prefixes, length, mobility, delay in _PHYSICS_GROUPS:
        if not any(n == p or n.startswith(p + "_")
                   for n in names for p in prefixes):
            continue
        inputs = [("ParamAngleX", 60, "X"), ("ParamAngleZ", 40, "Angle"),
                  ("ParamBodyAngleX", 30, "X")]
        settings.append({
            "Id": gid,
            "Input": [{"Source": {"Target": "Parameter", "Id": pid},
                       "Weight": w, "Type": t, "Reflect": False}
                      for pid, w, t in inputs],
            "Output": [{"Destination": {"Target": "Parameter", "Id": out_param},
                        "VertexIndex": 1, "Scale": 1, "Weight": 100,
                        "Type": "Angle", "Reflect": False}],
            "Vertices": [
                {"Position": {"X": 0, "Y": 0}, "Mobility": 1, "Delay": 1,
                 "Acceleration": 1, "Radius": length},
                {"Position": {"X": 0, "Y": length}, "Mobility": mobility,
                 "Delay": delay, "Acceleration": 1.5, "Radius": length}],
            "Normalization": {
                "Position": {"Minimum": -10, "Default": 0, "Maximum": 10},
                "Angle": {"Minimum": -10, "Default": 0, "Maximum": 10}},
        })
    return {
        "Version": 3,
        "Meta": {"PhysicsSettingCount": len(settings),
                 "TotalInputCount": sum(len(s["Input"]) for s in settings),
                 "TotalOutputCount": sum(len(s["Output"]) for s in settings),
                 "VertexCount": sum(len(s["Vertices"]) for s in settings),
                 "EffectiveForces": {"Gravity": {"X": 0, "Y": -1},
                                     "Wind": {"X": 0, "Y": 0}}},
        "PhysicsSettings": settings,
        "note": "Draft physics3.json; must be imported/tuned in Cubism, "
                "unverified in runtime.",
    }
