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
The nose stays face-baked.  The mouth is split into upper/lower
only when a confident painted mouth line/blob is actually found in
the lower-centre face (or the user seeded it explicitly): on
shadowed painterly art forcing it out only makes skin patches, so
there it stays baked and no mouth parameters are emitted.  Brow
layers are thin arc bands of reassigned original pixels, never
recovered artwork.  Facial rigging follows the manual-mesh route:
sparse outline-traced meshes (never dense auto mesh), two eye-open
keyforms, three mouth-open keyforms, moderate deform paths -- a
budget a simple/beginner model can actually carry.
"""
from __future__ import annotations

import numpy as np

# back-to-front half-body minimum.  ``accessory`` is the generic slot for
# chains/ribbons/ornaments (rename it in seeds when you know what it is).
LIVE2D19_PARTS = (
    "background", "hair_back", "skirt", "body", "collar", "face",
    "eye_r", "eye_l", "brow_r", "brow_l",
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
    "mouth_upper": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "mouth_lower": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "mouth_interior": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "mouth": ["ParamMouthOpenY", "ParamMouthForm", "ParamAngleX", "ParamAngleY"],
    "brow_r": ["ParamBrowRY", "ParamBrowRAngle", "ParamAngleX", "ParamAngleY"],
    "brow_l": ["ParamBrowLY", "ParamBrowLAngle", "ParamAngleX", "ParamAngleY"],
    "face": ["ParamAngleX", "ParamAngleY", "ParamAngleZ"],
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
    ~0.24, just above the eyes at ~0.34 of face height;
    character-right eye at 0.22 of face width -- screen left).
    Nose/mouth get no template seeds: the mouth is detected
    from the painting when confident, else it stays baked.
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
        # low, flat and thin: at 0.20 the stroke sat in the bangs and
        # the layer came out as a hair block above the painted brow
        return {"points": [F(u, 0.24)], "bleed": 3,
                "radius": max(10, int(0.07 * fw)),
                "strokes": [[F(u - 0.12, 0.245), F(u, 0.225),
                             F(u + 0.12, 0.245)]]}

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
        # Off-colour stroke points snap onto the chain in the
        # watershed, so the radius only has to cover the chain's own
        # width, not the stroke's offset: a wide radius let the
        # flood claim a chunk of shoulder where the chain meets the
        # body.  Nudge via --template-out when the accessory sits
        # elsewhere.
        seeds.append({"name": "accessory",
                      "points": [P(0.92 * width, 0.10 * height)],
                      "radius": max(20, int(0.036 * width)),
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


def _row_intervals(row: np.ndarray):
    """[(x0, x1), ...] inclusive runs of True in one row."""
    xs = np.nonzero(row)[0]
    if len(xs) == 0:
        return []
    out, start, prev = [], int(xs[0]), int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x > prev + 1:
            out.append((start, prev))
            start = x
        prev = x
    out.append((start, prev))
    return out


def _brow_arc_band(mask: np.ndarray, dark: np.ndarray):
    """Thin arc band through a brow blob, or None if unconvincing.

    The painted brow merges into the bangs, so dark-pixel trimming
    alone leaves a hair block (swing art: brow_l 2058px, mostly
    bangs).  What a brow layer needs is a thin movable arc: fit a
    robust quadratic through the per-column 75th-percentile dark y
    (the brow line sits at the bottom of the bangs mass, so the
    median rides too high) and keep
    only pixels within a few px of it.  The band is reassigned
    original pixels (brow line plus crossing strand bits), not a
    recovered brow.  Guards keep odd blobs on the old dark trim."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    width, height = x1 - x0 + 1, y1 - y0 + 1
    if width < 24 or height < 8 or width < 1.8 * height:
        return None
    if (mask & dark).sum() < 0.30 * mask.sum():
        return None
    cols, cents, weights = [], [], []
    for x in range(x0, x1 + 1):
        col = np.nonzero(mask[:, x] & dark[:, x])[0]
        if len(col) >= 3:
            cols.append(x)
            cents.append(float(np.percentile(col, 75)))
            weights.append(len(col))
    if len(cols) < max(12, width // 3):
        return None
    cols = np.asarray(cols, float)
    cents = np.asarray(cents, float)
    weights = np.asarray(weights, float)
    u = (cols - (x0 + x1) / 2) / max(1.0, width / 2)
    degree = 2 if width >= 40 else 1
    keep = np.ones(len(cols), bool)
    coef = None
    for _ in range(4):
        coef = np.polyfit(u[keep], cents[keep], degree,
                          w=np.sqrt(weights[keep]))
        resid = cents - np.polyval(coef, u)
        mad = np.median(np.abs(resid[keep]
                               - np.median(resid[keep]))) + 1.0
        new_keep = np.abs(resid) < max(4.0, 3.0 * mad)
        if new_keep.sum() < max(10, len(cols) // 3):
            break
        keep = new_keep
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    arc = np.polyval(coef, (xx - (x0 + x1) / 2) / max(1.0, width / 2))
    # +-~3px, not 5: at 5 the band read as a straight magenta slab
    # sitting on the eye in the overlay, thicker than the painted brow
    half = max(2.0, min(3.2, width * 0.028))
    band = mask & (np.abs(yy - arc) <= half)
    if not (0.12 * mask.sum() <= band.sum() <= 0.80 * mask.sum()):
        return None
    band_xs = np.nonzero(band)[1]
    if len(band_xs) == 0 or band_xs.max() - band_xs.min() + 1 < 0.7 * width:
        return None
    return band


def _clean_accessory_terminal(by_name, lum):
    """Trim a long thin accessory's terminal shoulder chunk/strand.

    Where a swing chain meets the body the flood claims a shoulder
    wedge and a hair strand beside the last links (swing art:
    accessory rows widen 24px -> 46px at the bottom).  The chain's
    own typical row width (upper 70%) is the ruler: in the terminal
    30%, main-interval excess on the body-facing side returns to
    ``body`` and separated thin side intervals (the strand) return
    to front hair.  Only long thin accessories with a body to
    receive the wedge are touched; every pixel moves, none drops."""
    acc = by_name.get("accessory")
    body = by_name.get("body")
    if acc is None or body is None or not acc.mask.any() \
            or not body.mask.any():
        return
    ys, xs = np.nonzero(acc.mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    height, width = y1 - y0 + 1, x1 - x0 + 1
    if height < 120 or height < 2.2 * width:
        return
    upper_end = y0 + int(0.70 * height)
    widths = []
    for y in range(y0, upper_end):
        intervals = _row_intervals(acc.mask[y])
        if intervals:
            widths.append(max(b - a + 1 for a, b in intervals))
    if len(widths) < 40:
        return
    typical = float(np.median(widths))
    if not 4 <= typical <= 80:
        return
    body_cx = float(np.nonzero(body.mask)[1].mean())
    bottom = acc.mask[y0 + int(0.85 * height):y1 + 1]
    bottom_xs = np.nonzero(bottom)[1]
    if len(bottom_xs) == 0:
        return
    trim_left = body_cx < float(bottom_xs.mean())
    hair = None
    for name in (("hair_front_03", "hair_front_02", "hair_front")
                 if trim_left else
                 ("hair_front_01", "hair_front_02", "hair_front")):
        if by_name.get(name) is not None:
            hair = by_name[name]
            break
    to_body = np.zeros_like(acc.mask)
    to_hair = np.zeros_like(acc.mask)
    cap = int(round(1.05 * typical))
    # predicted outer edge (away from the body) from the upper
    # chain: at the shoulder the wedge interval can be wider than
    # the chain and its centre can sit nearer the extrapolated
    # centreline, but the links' outer edge stays smooth while the
    # wedge's outer edge jumps inward -- nearest outer edge wins
    fit_rows, fit_edges = [], []
    for y in range(y0 + int(0.35 * height), y0 + int(0.68 * height)):
        intervals = _row_intervals(acc.mask[y])
        if intervals:
            main = max(intervals, key=lambda ab: ab[1] - ab[0])
            if main[1] - main[0] + 1 < 1.5 * typical:
                fit_rows.append(y)
                fit_edges.append(main[1] if trim_left else main[0])
    # track the outer edge row by row with a decaying slope: a
    # straight extrapolation overshoots where the chain bends
    # vertical at the body, and then the wedge wins again
    predicted_edge = None
    edge_slope = 0.0
    if len(fit_rows) >= 20:
        edge_slope = float(np.clip(np.polyfit(fit_rows, fit_edges, 1)[0],
                                   -0.35, 0.35))
        predicted_edge = float(fit_edges[-1])
    for y in range(y0 + int(0.68 * height), y1 + 1):
        intervals = _row_intervals(acc.mask[y])
        if not intervals:
            continue
        if predicted_edge is not None:
            predicted_edge += edge_slope
            edge_slope *= 0.995
            # a 1-2px sliver at the predicted edge is not the chain:
            # without this the real interval becomes "secondary",
            # too wide to trim, and the wedge survives that row
            candidates = [ab for ab in intervals
                          if ab[1] - ab[0] + 1 >= max(4.0, 0.3 * typical)] \
                or intervals
            main = min(candidates,
                       key=lambda ab: abs((ab[1] if trim_left else ab[0])
                                          - predicted_edge))
            actual_edge = main[1] if trim_left else main[0]
            predicted_edge = 0.7 * predicted_edge + 0.3 * actual_edge
        else:
            main = max(intervals, key=lambda ab: ab[1] - ab[0])
        for a, b in intervals:
            if (a, b) == main:
                continue
            separated = b < main[0] - 1 if trim_left else a > main[1] + 1
            if not separated:
                continue
            width_ab = b - a + 1
            if width_ab < 0.75 * typical:
                # thin separated interval = hair strand
                to_hair[y, a:b + 1] = acc.mask[y, a:b + 1]
            elif width_ab <= 1.4 * typical:
                # wider one is the shoulder wedge itself
                to_body[y, a:b + 1] = acc.mask[y, a:b + 1]
            else:
                # very wide separated interval: wedge or a second
                # rope?  The wedge merges into the body below, a
                # rope keeps going as accessory.  (Sky-trimming the
                # chain fringe shrank ``typical`` on the swing art
                # until the 32px wedge exceeded 1.4*typical and
                # survived as a tab west of the chain.)  The body
                # check alone misses the wedge rows just above
                # where it joins the chain: below them is the wedge
                # itself (accessory), not body, so two highlight
                # bars survived at the shoulder.  There the gap
                # between wedge and chain closes within a few rows
                # as they merge into one terminal mass; a second
                # rope's gap stays open.  Either sign trims it.
                below = body.mask[y + 1:y + 25, a:b + 1]
                gap_a, gap_b = (b + 1, main[0] - 1) if trim_left \
                    else (main[1] + 1, a - 1)
                gap_below = acc.mask[y + 1:y + 16, gap_a:gap_b + 1]
                gap_closes = gap_below.size and \
                    gap_below.mean(1).max() > 0.8
                if (below.size and below.any(0).mean() > 0.35) \
                        or gap_closes:
                    to_body[y, a:b + 1] = acc.mask[y, a:b + 1]
        main_width = main[1] - main[0] + 1
        if main_width > 1.15 * typical:
            if trim_left:
                to_body[y, main[0]:main[1] - cap + 1] = \
                    acc.mask[y, main[0]:main[1] - cap + 1]
            else:
                to_body[y, main[0] + cap:main[1] + 1] = \
                    acc.mask[y, main[0] + cap:main[1] + 1]
    removed = to_body | to_hair
    if removed.sum() == 0 or removed.sum() > 0.25 * acc.mask.sum():
        return
    if hair is None:
        to_body |= to_hair
        to_hair[:] = False
    body.mask |= to_body
    if hair is not None:
        hair.mask |= to_hair
    acc.mask &= ~removed


def _move_face_intrusions(by_name, lum, skin_med):
    """Move hair masses / sky-collar chunks baked into ``face`` out.

    The strand cleanup only catches thin locally-dark lines; on the
    swing art the face layer also held a 3.1k-px dark hair mass over
    the cheek/jaw and a 1.5k-px pale sky+collar chunk below the chin
    (face dark<45: 4686px, bright>110: 2309px of 37270).  A connected
    component far from skin tone that touches the part it belongs to
    is an intrusion: dark components touching a hair part move to
    hair, bright ones touching background/collar move there, split
    by nearest target inside the component (the sky+collar chunk
    touches both).  Isolated dark/bright components -- painted
    features, highlights, chin shadow -- touch no such part and
    stay.  A second, shallower dark tier (skin-30) catches strand
    bundles on the cheek that are not dark enough for the first
    tier (swing art: a 103px bundle at median luminance 49 vs skin
    83, touching hair_side_l along 49px); it is size-capped and
    barred from components touching collar/body, because the neck
    shadow is the same luminance but far larger and collar-bound --
    it is skin shading and stays.  Every pixel moves, none drops;
    capped at 30% of face."""
    from .core import _chamfer_distance, _components, _dilate
    face = by_name.get("face")
    if face is None or not face.mask.any():
        return
    hair = [n for n in by_name if n.startswith("hair")]
    # (condition, targets, max component size, forbidden neighbours,
    #  max centroid height as a fraction of the face bbox)
    jobs = [(lambda: face.mask & (lum < skin_med - 38), hair,
             None, (), None),
            (lambda: face.mask & (lum < skin_med - 30), hair,
             400, ("collar", "body", "skirt"), 0.72),
            (lambda: face.mask & (lum > skin_med + 27),
             [n for n in ("background", "collar") if n in by_name],
             None, (), None)]
    _, fy0, _, fy1 = face.bbox()
    budget = 0.30 * face.mask.sum()
    for cond_fn, targets, max_size, forbidden, max_v in jobs:
        cond = cond_fn()
        if not targets or cond.sum() < 20:
            continue
        comp = _components(np.zeros(lum.shape, np.int32), cond)
        ids, counts = np.unique(comp[cond], return_counts=True)
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if size < 20 or size > budget \
                    or (max_size is not None and size > max_size):
                continue
            m = comp == cid
            if max_v is not None and fy1 > fy0:
                # shallow tier only above the jaw: the same
                # luminance under the chin is neck shadow (swing
                # art: a 247px jaw-shadow component touching
                # hair_back), not a cheek strand bundle
                cy = float(np.nonzero(m)[0].mean())
                if (cy - fy0) / (fy1 - fy0) > max_v:
                    continue
            ring = _dilate(m, 1) & ~m
            if any(n in by_name and (ring & by_name[n].mask).sum() >= 5
                   for n in forbidden):
                continue
            touching = [t for t in targets
                        if (ring & by_name[t].mask).sum() >= 5]
            if not touching:
                continue
            if len(touching) == 1:
                by_name[touching[0]].mask |= m
            else:
                ys, xs = np.nonzero(m)
                y0, y1 = max(0, ys.min() - 2), ys.max() + 3
                x0, x1 = max(0, xs.min() - 2), xs.max() + 3
                dists = np.stack([
                    _chamfer_distance(by_name[t].mask[y0:y1, x0:x1])
                    for t in touching])
                nearest = dists.argmin(0)
                crop = m[y0:y1, x0:x1]
                for i, t in enumerate(touching):
                    sub = np.zeros_like(m)
                    sub[y0:y1, x0:x1] = crop & (nearest == i)
                    by_name[t].mask |= sub
            face.mask &= ~m
            budget -= size


def _reclaim_accessory_envelope(by_name, lum):
    """Reclaim link fragments hair/body stole inside the chain's own
    row envelope.  Where the chain passes the hair/shoulder the flood
    interleaves: single links land in hair_front/body (swing art:
    355px inside the accessory row envelope, luminance within +-26
    of the chain median, vs hair/body near-black).  Only pixels
    inside the per-row envelope (expanded 4px) with chain-like
    luminance move -- region-growing outward from the chain instead
    ate the shoulder highlight, whose luminance matches the links.
    Capped at 15% of the accessory; every pixel moves, none drops."""
    acc = by_name.get("accessory")
    donors = [by_name[n] for n in by_name
              if n.startswith("hair") or n == "body"]
    if acc is None or not donors or acc.mask.sum() < 500:
        return
    med = float(np.median(lum[acc.mask]))
    env = np.zeros_like(acc.mask)
    for y in range(acc.mask.shape[0]):
        row = np.nonzero(acc.mask[y])[0]
        if len(row):
            env[y, max(0, row.min() - 4):row.max() + 5] = True
    from .core import _chamfer_distance
    # within 3px of existing links too: envelope alone reclaimed a
    # 28px shoulder-highlight tab west of the chain on the swing art
    cand = env & ~acc.mask & (np.abs(lum - med) < 26) \
        & (_chamfer_distance(acc.mask) <= 3.0)
    takes = [(donor, cand & donor.mask) for donor in donors]
    moved = np.zeros_like(acc.mask)
    for _, take in takes:
        moved |= take
    if moved.sum() == 0 or moved.sum() > 0.15 * acc.mask.sum():
        return  # implausible volume: guess nothing, move nothing
    for donor, take in takes:
        donor.mask &= ~take
    acc.mask |= moved


def _reclaim_accessory_components(by_name, lum):
    """Reclaim whole link components hair/body stole from the chain.

    The envelope reclaim only reaches 3px from existing links, so a
    whole detached link (swing art: 153px in hair_front_03, 171px
    in body, luminance 47-69 vs chain median 57, hair/body medians
    near 10) kept its interior and stayed a floating blob in the
    wrong layer.  A small detached component in hair/body whose
    median luminance matches the chain and that touches the chain
    is a link, not hair: move it whole.  Two passes, because one
    stolen link often shields the next (the 80px hair_front_03
    link touched only body until the body link above it moved).
    Wide thin bars are refused: the shoulder highlight strips the
    terminal trim had just returned to body are chain-luminance
    bars (33x5 and 35x3px on the swing art) touching the chain at
    one end, and reclaiming them whole re-grew the tab west of the
    last links.  A link is compact; a highlight strip is not.
    The donor's main mass never moves; capped at 15% of the
    accessory per call; every pixel moves, none drops."""
    from .core import _components, _dilate
    acc = by_name.get("accessory")
    donors = [by_name[n] for n in by_name
              if n.startswith("hair") or n == "body"]
    if acc is None or not donors or acc.mask.sum() < 500:
        return
    med = float(np.median(lum[acc.mask]))
    budget = 0.15 * acc.mask.sum()
    for _ in range(2):
        moved_any = False
        for donor in donors:
            if not donor.mask.any():
                continue
            comp = _components(np.zeros(lum.shape, np.int32), donor.mask)
            ids, counts = np.unique(comp[donor.mask], return_counts=True)
            main = ids[np.argmax(counts)]
            for cid, size in zip(ids.tolist(), counts.tolist()):
                if cid == main or size < 8 or size > 600 \
                        or size > 0.05 * donor.mask.sum() \
                        or size > budget:
                    continue
                m = comp == cid
                ys, xs = np.nonzero(m)
                bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                if bw >= 20 and bw >= 3 * bh:
                    continue  # shoulder highlight bar, not a link
                if abs(float(np.median(lum[m])) - med) > 30:
                    continue
                ring = _dilate(m, 1) & ~m
                if (ring & acc.mask).sum() < 3:
                    continue
                donor.mask &= ~m
                acc.mask |= m
                budget -= size
                moved_any = True
        if not moved_any:
            break


def _return_detached_accessory_strands(by_name, lum):
    """Return hair-highlight strands claimed by ``accessory``.

    Where the chain passes the hair edge the flood also claims the
    bright rim strand beside it (swing art: a detached 143px,
    10x41px strand at median luminance 72 vs the chain's 57,
    touching hair_front_03 and sky, floating west of the links --
    it would swing with the chain, not the hair).  A detached
    accessory component that is thin and tall, brighter than the
    chain itself, and hugging a hair part is that strand, not an
    occluded link: links are as wide as the chain and share its
    luminance.  It moves to the hair part it touches most; the
    main chain mass never moves; pixels move, none drop."""
    from .core import _components, _dilate
    acc = by_name.get("accessory")
    hair = [n for n in by_name if n.startswith("hair")]
    if acc is None or not hair or acc.mask.sum() < 500:
        return
    med = float(np.median(lum[acc.mask]))
    comp = _components(np.zeros(lum.shape, np.int32), acc.mask)
    ids, counts = np.unique(comp[acc.mask], return_counts=True)
    main = ids[np.argmax(counts)]
    body = by_name.get("body")
    for cid, size in zip(ids.tolist(), counts.tolist()):
        if cid == main or size < 30 or size > 0.05 * acc.mask.sum():
            continue
        m = comp == cid
        ys, xs = np.nonzero(m)
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if bw > 12 or bh < 3 * bw:
            continue  # link-shaped: keep
        if float(np.median(lum[m])) < med + 8:
            continue  # chain luminance: an occluded segment, keep
        ring = _dilate(m, 1) & ~m
        if body is not None and (ring & body.mask).sum() >= 5:
            continue
        touching = [(int((ring & by_name[n].mask).sum()), n)
                    for n in hair]
        touching = [t for t in touching if t[0] >= 10]
        if not touching:
            continue
        by_name[max(touching)[1]].mask |= m
        acc.mask &= ~m


def _reclaim_accessory_background_segments(by_name, lum):
    """Reclaim chain segments the flood filed in ``background``.

    The accessory template seeds one chain; the swing's other
    chain passes behind the hair and re-emerges beside the
    shoulder, where the flood gives it to the background (swing
    art: a 762px link core at x547-576, y634-718, median
    luminance 102 against sky ~172, touching hair_back above and
    body below) -- it would stay painted on the backdrop while
    the seeded chain sways.  A locally-dark component inside the
    background that is thin, tall and link-filled (fill ratio
    well under a solid bar: links have sky holes), at chain-like
    luminance (backlit links run brighter than the seeded chain,
    dark hair strands run far darker), and touching the
    character at an end is that missing segment.  The core then
    grows a few px into weaker local contrast to recover link
    edges the strict core threshold shaved.

    Segments that touch nothing need geometry instead of contact,
    or they stay scenery (tree tips, distant poles).  Two shapes
    of evidence, measured on the swing art: a segment *collinear*
    with an accessory component's axis -- the far chain's top
    links (1354px core, x679-714, y0-123) sit 2px off the axis
    line of the shoulder segment reclaimed by contact, 633px
    along it, the hair hiding the middle -- and a *parallel
    cluster*: the swing's second rope is a straight bar parallel
    to the seeded chain (angle within 3 degrees) whose strict
    dark core breaks into 6 segments all ~100px to its side,
    because the bar's local contrast (19-31) straddles the core
    threshold.  Reclaiming only those fragments would tear the
    bar when the accessory sways, so a cluster of >=3 parallel
    segments at one offset reclaims its whole corridor (weaker
    contrast, fitted line, extension past the end segments while
    the bar lasts); a lone parallel segment is not evidence and
    stays background.  Contact and collinear moves are each
    capped at 25% of the accessory, the corridor at its whole
    size; every pixel moves, none drops."""
    from .core import _box_filter, _chamfer_distance, _components, _dilate
    acc = by_name.get("accessory")
    bg = by_name.get("background")
    if acc is None or bg is None or acc.mask.sum() < 500 \
            or not bg.mask.any():
        return
    char = np.zeros_like(bg.mask)
    for name, part in by_name.items():
        if name not in ("background", "accessory"):
            char |= part.mask
    if not char.any():
        return
    acc0 = int(acc.mask.sum())
    acc_med = float(np.median(lum[acc.mask]))
    local = _box_filter(lum, 15)
    cond = bg.mask & (local - lum > 25)
    if cond.sum() < 150:
        return
    comp = _components(np.zeros(lum.shape, np.int32), cond)
    ids, counts = np.unique(comp[cond], return_counts=True)
    max_w = max(24.0, 0.035 * lum.shape[1])

    def axis_of(mask):
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        cen = pts.mean(0)
        cov = np.cov((pts - cen).T)
        vals, vecs = np.linalg.eigh(cov)
        axis = vecs[:, -1]
        elong = float(np.sqrt(vals[-1] / max(vals[0], 1e-9)))
        return cen, axis, elong, pts

    # candidate cores: thin, tall, link-filled, chain luminance
    cands = []
    for cid, size in zip(ids.tolist(), counts.tolist()):
        if size < 150:
            continue
        m = comp == cid
        ys, xs = np.nonzero(m)
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if bw > max_w or bh < 2.2 * bw or bh < 40:
            continue  # wide mass or stub, not a chain segment
        if not 0.15 <= size / (bw * bh) <= 0.45:
            continue  # solid bar / scattered sparks, not links
        med = float(np.median(lum[m]))
        if not acc_med - 15 <= med <= acc_med + 55:
            continue  # hair-dark or sky-pale, not chain luminance
        cen, axis, elong, _ = axis_of(m)
        cands.append({"mask": m, "size": size, "bw": bw,
                      "cen": cen, "axis": axis, "elong": elong})
    if not cands:
        return

    def take(cand, budget):
        """Move a candidate core (+ weak-contrast edge grow)."""
        m = cand["mask"] & bg.mask
        if not m.any() or m.sum() > budget:
            return 0
        grow = bg.mask & (local - lum > 8) \
            & (_chamfer_distance(m) <= 6.0)
        if grow.sum() > 1.6 * cand["size"] or grow.sum() > budget:
            grow = m
        bg.mask &= ~grow
        acc.mask |= grow
        cand["taken"] = True
        return int(grow.sum())

    def acc_axes():
        acomp = _components(np.zeros(lum.shape, np.int32), acc.mask)
        aids, acounts = np.unique(acomp[acc.mask], return_counts=True)
        out = []
        for cid, size in zip(aids.tolist(), acounts.tolist()):
            if size < 150:
                continue
            cen, axis, elong, _ = axis_of(acomp == cid)
            out.append((size, cen, axis, elong))
        return sorted(out, reverse=True)

    # 1. contact: segment touching the character at an end
    budget = 0.25 * acc0
    for cand in cands:
        ring = _dilate(cand["mask"], 1) & ~cand["mask"]
        if (ring & char).sum() >= 8:
            budget -= take(cand, budget)

    # 2. collinear: on an accessory component's axis line, beyond
    #    a gap (the occluder hides the middle of the strand)
    axes = acc_axes()
    budget = 0.25 * acc0
    for cand in cands:
        if cand.get("taken") or cand["elong"] < 2.5:
            continue
        for _, acen, aaxis, aelong in axes:
            if aelong < 3.0:
                continue
            cosang = abs(float(cand["axis"] @ aaxis))
            if cosang < 0.9976:  # >4 degrees off parallel
                continue
            perp = abs(float(np.cross(aaxis, cand["cen"] - acen)))
            # within one strand width of the axis line: the
            # reference segment's own core can bend where it
            # borders returned sky (swing shoulder core grew
            # 762->826px into the sky wedge's shadow edge and
            # its axis swung 2px -> 23px off the top segment,
            # bw 36) -- 0.35*bw lost the whole top chain, while
            # a parallel strand sits ~100px away, far outside
            if perp <= max(10.0, 0.8 * cand["bw"]):
                budget -= take(cand, budget)
                break

    # 3. parallel cluster: >=3 segments parallel to the main
    #    accessory axis at one offset = a second strand; reclaim
    #    its whole corridor, not just the strict-core fragments
    axes = acc_axes()
    if not axes:
        return
    _, mcen, maxis, _ = axes[0]
    pool = []
    for cand in cands:
        if cand.get("taken") or cand["elong"] < 2.5:
            continue
        cosang = abs(float(cand["axis"] @ maxis))
        if cosang < 0.9981:  # >3.5 degrees off parallel
            continue
        cand["perp"] = float(np.cross(maxis, cand["cen"] - mcen))
        pool.append(cand)
    pool.sort(key=lambda c: c["perp"])
    clusters = []
    for i, cand in enumerate(pool):
        group = [c for c in pool[i:]
                 if c["perp"] - cand["perp"] <= 30.0]
        if len(group) >= 3 and sum(c["size"] for c in group) >= 500:
            clusters.append(group)
    if not clusters:
        return
    # the cluster with the most core evidence wins; one corridor
    group = max(clusters, key=lambda g: sum(c["size"] for c in g))
    cores = np.zeros_like(bg.mask)
    for cand in group:
        cores |= cand["mask"]
    cen, axis, _, pts = axis_of(cores)
    if axis[1] < 0:
        axis = -axis
    along_pts = (pts - cen) @ axis
    span = float(along_pts.max() - along_pts.min())
    lo = float(along_pts.min()) - 0.75 * span
    hi = float(along_pts.max()) + 0.75 * span
    yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
    rel = np.stack([xx - cen[0], yy - cen[1]], -1).astype(np.float32)
    along = rel @ axis.astype(np.float32)
    perp = np.abs(rel @ np.array([-axis[1], axis[0]], np.float32))
    half_w = min(14.0, max(6.0, 0.008 * lum.shape[1]))
    corridor = bg.mask & (perp <= half_w) & (local - lum > 8) \
        & (along >= lo) & (along <= hi)
    corridor |= cores & bg.mask
    if not corridor.any() or corridor.sum() > acc0:
        return
    med = float(np.median(lum[corridor]))
    if not acc_med - 15 <= med <= acc_med + 55:
        return  # corridor median is not chain luminance
    # continuity: the bar must actually run the corridor, not be
    # three unrelated scraps that happen to share an offset
    bins = np.floor((along[corridor] - lo) / 10.0).astype(int)
    occupied = np.unique(bins)
    if len(occupied) < 3 or \
            len(occupied) < 0.75 * (occupied.max() - occupied.min() + 1):
        return
    bg.mask &= ~corridor
    acc.mask |= corridor
    for cand in group:
        cand["taken"] = True
    # corridor overshoot: the extension past the end segments
    # also grabs dark scenery strokes that happen to lie inside
    # the fitted corridor (swing art: 159+48px of bush at lum
    # 28/36 west of the skirt, below where the rope ends behind
    # it, detached from the rope itself).  A corridor component
    # that touches no core segment and runs far darker than
    # chain luminance (the candidate gate already refuses cores
    # below acc_med-15) is scenery, not bar: it returns to
    # background.  Components touching a core are the bar and
    # its weak-contrast edges, however dark their shadow side.
    comp = _components(np.zeros(lum.shape, np.int32), corridor)
    ids, counts = np.unique(comp[corridor], return_counts=True)
    core_ring = _dilate(cores, 1)
    for cid, size in zip(ids.tolist(), counts.tolist()):
        m = comp == cid
        if (m & core_ring).any():
            continue
        if float(np.median(lum[m])) >= acc_med - 15:
            continue
        acc.mask &= ~m
        bg.mask |= m

def _return_bright_hair_fragments(by_name, lum, skin_med):
    """Return neck/collar fragments baked into front hair.

    Below the chin the flood interleaves hair tips with neck shadow
    and collar cloth: swing art held ~800px of detached bright
    components (median luminance 46-65, hair medians 10-31, skin
    median 84) inside hair_front_01/02, touching face/collar --
    they would swing with the hair physics.  A small detached hair
    component far brighter than its own hair mass and near skin
    tone, touching face/collar (and not background, which would
    make it sky between hair tips), belongs to the part it touches,
    split by nearest target.  Dark strand components stay hair.
    Capped at 5% of the receiving face; pixels move, none drop."""
    from .core import _chamfer_distance, _components, _dilate
    face = by_name.get("face")
    if face is None or not face.mask.any():
        return
    targets = [n for n in ("face", "collar") if n in by_name]
    bg = by_name.get("background")
    budget = 0.05 * face.mask.sum()
    for name in [n for n in by_name if n.startswith("hair_front")]:
        donor = by_name[name]
        if not donor.mask.any():
            continue
        hair_med = float(np.median(lum[donor.mask]))
        comp = _components(np.zeros(lum.shape, np.int32), donor.mask)
        ids, counts = np.unique(comp[donor.mask], return_counts=True)
        main = ids[np.argmax(counts)]
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if cid == main or size < 20 or size > 400 or size > budget:
                continue
            m = comp == cid
            med = float(np.median(lum[m]))
            if med < hair_med + 20 or med < skin_med - 40:
                continue
            ring = _dilate(m, 1) & ~m
            if bg is not None and (ring & bg.mask).sum() >= 10:
                continue  # sky between hair tips, not neck
            touching = [t for t in targets
                        if (ring & by_name[t].mask).sum() >= 5]
            if not touching:
                continue
            if len(touching) == 1:
                by_name[touching[0]].mask |= m
            else:
                ys, xs = np.nonzero(m)
                y0, y1 = max(0, ys.min() - 2), ys.max() + 3
                x0, x1 = max(0, xs.min() - 2), xs.max() + 3
                dists = np.stack([
                    _chamfer_distance(by_name[t].mask[y0:y1, x0:x1])
                    for t in touching])
                nearest = dists.argmin(0)
                crop = m[y0:y1, x0:x1]
                for i, t in enumerate(touching):
                    sub = np.zeros_like(m)
                    sub[y0:y1, x0:x1] = crop & (nearest == i)
                    by_name[t].mask |= sub
            donor.mask &= ~m
            budget -= size


def _return_sky_in_hair(by_name, rgba, lum):
    """Return sky claimed by dark hair layers to ``background``.

    Where strands fly apart the flood fills the gaps between them
    with hair: on the swing art hair_front_01 held an 8.1k-px
    sky/firework component west of the hair tips (median luminance
    145, hair median 31) and hair_back held sky patches below the
    tips -- those layers would swing a slab of sky with the hair
    physics.  The same flood wedge lands in dark clothing: the
    swing coat (``body``, median luminance 7) held a 2.5k-px sky
    wedge above the shoulder (lum 162, colour 8 from the sky
    touching it) that would sway with the body.  A pixel far
    brighter than its (dark) part and more than 3.5px from the
    part's dark core is not a rim highlight (highlights hug the
    core and stay); it moves only when its whole component's
    median colour matches the background -- the local ring
    median (< 50, sky matches neighbouring sky) or the global
    background median (< 70, for a bright sky gap beside dark
    cloud shadow).  A white sleeve or hair ornament matches
    neither.  Light parts (median > 45) are
    skipped entirely -- bright is their own colour.  Capped at
    25% of a part; every pixel moves, none drops."""
    from .core import _chamfer_distance, _components, _dilate
    bg = by_name.get("background")
    if bg is None or not bg.mask.any():
        return
    rgb = rgba[..., :3].astype(np.float32)
    bg_med = np.median(rgb[bg.mask], axis=0)
    for name in [n for n in by_name
                 if n.startswith("hair") or n in ("body", "skirt")]:
        part = by_name[name]
        if not part.mask.any():
            continue
        med = float(np.median(lum[part.mask]))
        if med > 45:
            continue  # light hair: bright pixels are the hair itself
        core = part.mask & (lum < med + 25)
        if core.sum() >= 0.3 * part.mask.sum():
            cand = part.mask & (lum > max(90.0, med + 60)) \
                & (_chamfer_distance(core) > 3.5)
            if cand.any() and cand.sum() <= 0.25 * part.mask.sum():
                comp = _components(np.zeros(lum.shape, np.int32), cand)
                ids, counts = np.unique(comp[cand], return_counts=True)
                move = np.zeros_like(cand)
                for cid, size in zip(ids.tolist(), counts.tolist()):
                    m = comp == cid
                    comp_med = np.median(rgb[m], axis=0)
                    ring_bg = _dilate(m, 1) & ~m & bg.mask
                    # either match counts: the sky actually
                    # touching it (a global median mixes trees/
                    # shadow into the sky and misses bright
                    # firework wedges), or the global background
                    # (the touching ring can be dark cloud/strand
                    # shadow beside a bright sky gap -- swing
                    # hair east edge, local distance 81-147,
                    # global 20-44).  A white sleeve/ornament
                    # matches neither.
                    if float(np.linalg.norm(
                            comp_med - bg_med)) < 70:
                        move |= m
                    elif ring_bg.sum() >= 5:
                        local_med = np.median(rgb[ring_bg], axis=0)
                        if float(np.linalg.norm(
                                comp_med - local_med)) < 50:
                            move |= m
                if move.any():
                    part.mask &= ~move
                    bg.mask |= move
        # detached bright islands the pixel rule cannot reach: a
        # small component of the hair mask floating in sky (swing
        # art: 59px at lum 79 in hair_front_01, 36px at lum 125
        # in hair_front_03, each ringed only by background) is a
        # sky/firework gap between strands, not hair -- the pixel
        # rule missed them on luminance (79 < 90) and on distance
        # to the dark core (the 36px island hugs a strand).  An
        # ornament enclosed in hair touches the main mass and is
        # part of its component; a neck/collar fragment touches
        # face/collar.  Only an island whose ring is background,
        # far brighter than the hair mass, moves.  Hair only: a
        # detached bright clothing fragment is not judged here.
        if not name.startswith("hair"):
            continue
        comp = _components(np.zeros(lum.shape, np.int32), part.mask)
        ids, counts = np.unique(comp[part.mask], return_counts=True)
        if len(ids) < 2:
            continue
        main = ids[np.argmax(counts)]
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if cid == main or size < 20 or size > 400:
                continue
            m = comp == cid
            if float(np.median(lum[m])) < med + 40:
                continue  # dark detached strand: hair, wherever it sits
            ring = _dilate(m, 1) & ~m
            bg_touch = int((ring & bg.mask).sum())
            other_touch = max(
                (int((ring & q.mask).sum())
                 for n, q in by_name.items()
                 if n not in (name, "background")), default=0)
            if bg_touch >= 15 and other_touch <= 4:
                part.mask &= ~m
                bg.mask |= m


def _return_misplaced_face_strands(by_name, lum):
    """Return face-area strands the flood filed in the wrong hair.

    Two swing-art cases, both detached components (the donor's
    main mass never moves, every pixel moves, none drops):

    * A 151px cheek strand bundle landed in ``hair_back`` --
      behind the face layer, so it showed through a face-shaped
      hole and face completion could not invent skin under it
      (completion only grows under parts in *front*).  A small
      detached back-hair component ringed by face (touching face
      >=25px, background <=5px) is a front strand, not back hair:
      it moves to the front/side hair it touches most.
    * The painted eye_r lower-lash/shadow strip (229px, y492-497)
      split between hair_front_01/02 as wide thin horizontal
      strips hugging the eye's bottom edge, touching face -- it
      would swing with the bangs instead of travelling with the
      blink.  A detached front-hair strip that wide and thin
      (w>=15, h<=8, w>=3h) directly under an eye moves into that
      eye part, where the eye-detail split classifies its bottom
      band as lash_lower.  Diagonal cheek strands are tall, not
      wide-thin, and stay hair.
    * The mirror image above the eye: eyelid-shadow strips
      between brow and upper lash (swing art: four detached
      wide-thin strips, 57-167px, in hair_front_01/03, touching
      brow and eye) would swing with the bangs while the eye
      blinks under them.  A detached wide-thin front-hair strip
      in the brow-eye gap, mostly within the eye's column span
      and touching brow/eye, is eyelid: it moves to ``face``.
      Bangs tips hanging over the eye are tall strands, not
      wide-thin strips, and stay hair.
    * Forehead skin triangles between bangs strands, attached
      to the front-hair mass so no detached-component rule sees
      them (swing art: ~1.05k px of lum 50-65 skin inside hair
      of median 10-21, in patches up to 261px).  A bright core
      (lum above both hair median+28 and skin median-38) that
      fills its bbox like an area (fill>=0.25, w/h>=8 -- strand
      highlights are thin lines), sits in the forehead zone
      above the brows within the face span, reaches down toward
      the brow line and touches no background, is skin showing
      between strands: it moves to ``face``, leaving the strand
      fringe in hair.  Capped at 5% of the face.
    """
    from .core import _components, _dilate
    face = by_name.get("face")
    if face is None or not face.mask.any():
        return
    bg = by_name.get("background")
    front_hair = [n for n in by_name
                  if n.startswith("hair_front") or n.startswith("hair_side")]
    back = by_name.get("hair_back")
    if back is not None and back.mask.any() and front_hair:
        comp = _components(np.zeros(lum.shape, np.int32), back.mask)
        ids, counts = np.unique(comp[back.mask], return_counts=True)
        # back hair legitimately has two masses (both sides of the
        # head); only small detached pieces are candidates
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if size < 20 or size > 600 or size > 0.05 * back.mask.sum():
                continue
            m = comp == cid
            ring = _dilate(m, 1) & ~m
            if (ring & face.mask).sum() < 25:
                continue
            if bg is not None and (ring & bg.mask).sum() > 5:
                continue  # silhouette strand against sky: back hair
            touching = [(int((ring & by_name[n].mask).sum()), n)
                        for n in front_hair]
            touching = [t for t in touching if t[0] >= 5]
            if not touching:
                continue
            by_name[max(touching)[1]].mask |= m
            back.mask &= ~m
    eyes = [(n, by_name[n]) for n in ("eye_r", "eye_l")
            if by_name.get(n) is not None and by_name[n].mask.any()]
    if not eyes:
        return
    eye_boxes = []
    for name, part in eyes:
        ys, xs = np.nonzero(part.mask)
        eye_boxes.append((name, part, int(xs.min()), int(ys.min()),
                          int(xs.max()), int(ys.max())))
    for donor_name in [n for n in by_name if n.startswith("hair_front")]:
        donor = by_name[donor_name]
        if not donor.mask.any():
            continue
        comp = _components(np.zeros(lum.shape, np.int32), donor.mask)
        ids, counts = np.unique(comp[donor.mask], return_counts=True)
        main = ids[np.argmax(counts)]
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if cid == main or size < 20 or size > 600:
                continue
            m = comp == cid
            ys, xs = np.nonzero(m)
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if bw < 15 or bh > 8 or bw < 3 * bh:
                continue  # not a horizontal lash strip
            ring = _dilate(m, 1) & ~m
            if (ring & face.mask).sum() < 15:
                continue
            for _name, eye, ex0, _ey0, ex1, ey1 in eye_boxes:
                # strip sits at the eye's bottom edge, mostly
                # within the eye's column span
                overlap_x = min(xs.max(), ex1) - max(xs.min(), ex0) + 1
                if abs(int(ys.min()) - ey1) <= 6 and overlap_x >= 0.6 * bw:
                    eye.mask |= m
                    donor.mask &= ~m
                    break
    # eyelid-shadow strips in the brow-eye gap -> face, then
    # forehead skin patches attached to the front-hair mass
    brow_boxes = {}
    for eye_name, brow_name in (("eye_r", "brow_r"),
                                ("eye_l", "brow_l")):
        brow = by_name.get(brow_name)
        if brow is not None and brow.mask.any():
            bys, _bxs = np.nonzero(brow.mask)
            brow_boxes[eye_name] = (brow, int(bys.min()),
                                    int(bys.max()))
    if brow_boxes:
        for donor_name in [n for n in by_name
                           if n.startswith("hair_front")]:
            donor = by_name[donor_name]
            if not donor.mask.any():
                continue
            comp = _components(np.zeros(lum.shape, np.int32),
                               donor.mask)
            ids, counts = np.unique(comp[donor.mask],
                                    return_counts=True)
            main = ids[np.argmax(counts)]
            for cid, size in zip(ids.tolist(), counts.tolist()):
                if cid == main or size < 25 or size > 600:
                    continue
                m = comp == cid
                ys, xs = np.nonzero(m)
                bw = xs.max() - xs.min() + 1
                bh = ys.max() - ys.min() + 1
                if bw < 15 or bh > 10 or bw < 2.5 * bh:
                    continue  # bangs tip / strand, not an eyelid
                ring = _dilate(m, 1) & ~m
                for eye_name, eye, ex0, ey0, ex1, _ey1 in eye_boxes:
                    if eye_name not in brow_boxes:
                        continue
                    brow, brow_top, _brow_bot = brow_boxes[eye_name]
                    overlap_x = min(xs.max(), ex1) \
                        - max(xs.min(), ex0) + 1
                    if overlap_x < 0.6 * bw:
                        continue
                    if ys.min() < brow_top - 2 \
                            or ys.max() > ey0 + 10:
                        continue  # not in the brow-eye gap
                    if (ring & brow.mask).sum() \
                            + (ring & eye.mask).sum() < 15:
                        continue
                    face.mask |= m
                    donor.mask &= ~m
                    break
        # forehead skin between bangs strands -> face
        skin_med = float(np.median(lum[face.mask]))
        fys, fxs = np.nonzero(face.mask)
        face_h = int(fys.max() - fys.min() + 1)
        brow_top = min(v[1] for v in brow_boxes.values())
        brow_bot = max(v[2] for v in brow_boxes.values())
        budget = 0.05 * face.mask.sum()
        for donor_name in [n for n in by_name
                           if n.startswith("hair_front")]:
            donor = by_name[donor_name]
            if not donor.mask.any() or budget <= 0:
                continue
            hair_med = float(np.median(lum[donor.mask]))
            cand = donor.mask & (lum > max(hair_med + 28,
                                           skin_med - 38))
            if not cand.any():
                continue
            comp = _components(np.zeros(lum.shape, np.int32), cand)
            ids, counts = np.unique(comp[cand], return_counts=True)
            for cid, size in zip(ids.tolist(), counts.tolist()):
                if size < 40 or size > budget:
                    continue
                m = comp == cid
                ys, xs = np.nonzero(m)
                bw = xs.max() - xs.min() + 1
                bh = ys.max() - ys.min() + 1
                if bw < 8 or bh < 8 or size < 0.25 * bw * bh:
                    continue  # strand highlight line, not skin area
                if not (fxs.min() <= xs.mean() <= fxs.max()):
                    continue
                if not (brow_top - 0.4 * face_h <= ys.mean()
                        <= brow_bot):
                    continue
                if ys.max() < brow_top - 0.15 * face_h:
                    continue  # high on the bangs: highlight patch
                ring = _dilate(m, 1) & ~m
                if bg is not None and (ring & bg.mask).sum() > 0:
                    continue  # sky gap between strands
                face.mask |= m
                donor.mask &= ~m
                budget -= size


def _clean_face_features(by_name, rgba):
    """Brow arc bands, accessory sky/terminal trims, face strands.

    The nose stays baked into ``face``; a detected mouth has
    already been carved out before this pass.  Brow blobs
    (mostly bangs where the brow merges into hair) are cut to a
    thin fitted arc band; band-exterior dark pixels return to the
    matching front-hair cluster, light pixels to ``face``.  If the
    arc is unconvincing, fall back to dark-line trimming (skin
    returns to face; a keep-set under 8% is a stray strand, so the
    honest patch stays).  Face pixels that are locally dark thin
    lines are hair strands baked into the face; they move to the
    front-hair cluster over their x-third, and face completion
    then invents skin under them.  No pixel is lost: every
    reassignment is a move between parts."""
    from .core import _box_filter, _dilate
    face = by_name.get("face")
    if face is None or not face.mask.any():
        return
    lum = rgba[..., :3].astype(np.float32).mean(2)
    local = _box_filter(lum, 9)
    skin_med = float(np.median(lum[face.mask]))
    dark = (lum < skin_med - 22) | (local - lum > 20)
    for name, hair_names in (("brow_r", ("hair_front_01", "hair_front_02",
                                         "hair_front")),
                             ("brow_l", ("hair_front_03", "hair_front_02",
                                         "hair_front"))):
        part = by_name.get(name)
        if part is None or not part.mask.any():
            continue
        band = _brow_arc_band(part.mask, dark)
        if band is not None:
            # skin-bright pixels inside the band are forehead the arc
            # crossed, not brow: keep only the dark core (+1px body)
            core = _dilate(band & dark, 1) & band
            if core.sum() >= 0.4 * band.sum():
                band = core
            outside = part.mask & ~band
            hair = next((by_name[n] for n in hair_names
                         if by_name.get(n) is not None), None)
            if hair is not None:
                hair.mask |= outside & dark
                face.mask |= outside & ~dark
            else:
                face.mask |= outside
            part.mask = band
            continue
        keep = _dilate(part.mask & dark, 2) & part.mask
        if keep.sum() >= max(30, 0.08 * part.mask.sum()) \
                and keep.sum() < part.mask.sum():
            face.mask |= part.mask & ~keep
            part.mask = keep
    # sky between flying strands returns to background before the
    # strand/bright-fragment passes judge hair by its own median
    _return_sky_in_hair(by_name, rgba, lum)
    # accessory (chain) sky band: the flood claims a pale sky fringe
    # along the chain.  Pixels far brighter than the part median AND
    # not touching its darker core are sky, not links -- highlights
    # inside links hug the core (distance <=1) and stay.  They
    # return to background.  A uniformly pale accessory (ribbon)
    # has no dark core and is left alone.
    acc = by_name.get("accessory")
    bg = by_name.get("background")
    if acc is not None and bg is not None and acc.mask.sum() > 200:
        from .core import _chamfer_distance
        med = float(np.median(lum[acc.mask]))
        core = acc.mask & (lum < med + 15)
        if core.sum() > 0.2 * acc.mask.sum():
            # +38, not +50: link-hole sky on the swing chain sits
            # ~40 above the link median, so +50 left holes filled
            sky = acc.mask & (lum > med + 38) \
                & (_chamfer_distance(core) > 1.2)
            if 0 < sky.sum() < 0.4 * acc.mask.sum():
                bg.mask |= sky
                acc.mask &= ~sky
    _clean_accessory_terminal(by_name, lum)
    _reclaim_accessory_envelope(by_name, lum)
    _reclaim_accessory_components(by_name, lum)
    _return_detached_accessory_strands(by_name, lum)
    _reclaim_accessory_background_segments(by_name, lum)
    _move_face_intrusions(by_name, lum, skin_med)
    # stray strands in the face -> front hair cluster by x-third
    strands = face.mask & (local - lum > 12) & (lum < skin_med - 12)
    if strands.sum() >= 30:
        clusters = [by_name.get(f"hair_front_{i:02d}")
                    for i in (1, 2, 3)]
        if not any(clusters):
            clusters = [by_name.get("hair_front")]
        if any(clusters):
            ys, xs = np.nonzero(face.mask)
            x0, x1 = xs.min(), xs.max()
            for i, cluster in enumerate(clusters):
                if cluster is None:
                    continue
                lo = x0 + (x1 - x0) * i / len(clusters)
                hi = x0 + (x1 - x0) * (i + 1) / len(clusters)
                cols = np.arange(lum.shape[1])[None, :]
                take = strands & (cols >= lo) & (
                    cols < hi if i < len(clusters) - 1 else cols <= hi)
                if take.any():
                    cluster.mask |= take
                    face.mask &= ~take
    # after strand cleanup, not before: the strand rule itself
    # steals broad neck-shadow patches into hair (locally dark
    # against collar/sky), and only then do they exist as the
    # detached bright components this returns
    _return_bright_hair_fragments(by_name, lum, skin_med)
    # last, before the eye-detail split: cheek strands filed in
    # back hair and the lower-lash strip filed in front hair
    _return_misplaced_face_strands(by_name, lum)


def _cap_lash_runs(line: np.ndarray, top: bool, cap: int) -> np.ndarray:
    """Keep at most ``cap`` px of the topmost (or bottommost) dark
    run per column.  The painted lash merges into the dark iris
    with no luminance gap, so the whole contiguous dark column
    qualifies as "line"; capping from the run's outer edge keeps
    the lash and returns the iris top to the iris layer."""
    out = np.zeros_like(line)
    ys, xs = np.nonzero(line)
    if len(xs) == 0:
        return out
    for x in range(xs.min(), xs.max() + 1):
        col = np.nonzero(line[:, x])[0]
        if len(col) == 0:
            continue
        if top:
            start = col[0]
            keep = col[(col >= start) & (col < start + cap)]
            # only the first contiguous run, not fragments below a gap
            gaps = np.nonzero(np.diff(keep) > 1)[0]
            if len(gaps):
                keep = keep[:gaps[0] + 1]
        else:
            end = col[-1]
            keep = col[(col <= end) & (col > end - cap)]
            gaps = np.nonzero(np.diff(keep) > 1)[0]
            if len(gaps):
                keep = keep[gaps[-1] + 1:]
        out[keep, x] = True
    return out


def _bridge_lash_gaps(lash: np.ndarray, allowed: np.ndarray,
                      max_gap: int = 8) -> np.ndarray:
    """Fill short horizontal gaps in a lash band from ``allowed``.

    The thickness cap fragments the lash where the painted line
    lightens (swing eye_l: continuous slab -> 289px in patches);
    a blink keyform dragging a fragmented lash tears.  Gaps up to
    ``max_gap`` px between lash pixels in a row are bridged with
    eye pixels (taken from iris/white, partition preserved)."""
    out = lash.copy()
    ys, _ = np.nonzero(lash)
    for y in range(ys.min(), ys.max() + 1) if len(ys) else []:
        xs = np.nonzero(lash[y])[0]
        if len(xs) < 2:
            continue
        for a, b in zip(xs[:-1], xs[1:]):
            if 1 < b - a <= max_gap + 1:
                out[y, a:b + 1] |= allowed[y, a:b + 1]
    return out


def _split_eye_detail(mask: np.ndarray, rgba: np.ndarray):
    """Split one eye mask into white / iris / lash_upper / lash_lower.

    A whole-eye layer can only squash into a muddy blink; the Cubism
    blink keyform needs the upper lash to travel down over a clipped
    iris.  Classification is relative to the eye itself, because on
    shadowed painterly art the "white" is dark blue-grey (swing
    illustration: eye luminance p5-p95 = 18-59, no white at all):
    the darkest line pixels in the top/bottom bands are lashes,
    thickness-capped per column (the lash merges into the dark iris
    with no gap, so an uncapped top band came out as a thick slab
    over the whole iris top), the brightest ~12% of the rest is
    white/highlight, everything between is iris.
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
    p5, p20, p35, p75, p88, p95 = np.percentile(
        lum[mask], [5, 20, 35, 75, 88, 95])
    if p95 - p5 < 18:
        return {"iris": mask}
    ys, _ = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max()
    height = max(1, y1 - y0)
    v = (np.arange(mask.shape[0])[:, None] - y0) / height
    local = _box_filter(lum, 5)
    # upper lash: darkest fifth only (p35 swallowed the iris top),
    # capped to a lash-thick run per column, then 1px body
    line_up = mask & (v < 0.45) & ((lum <= p20) | (local - lum > 14))
    cap_up = max(3, int(0.16 * height))
    lash_upper = _dilate(_cap_lash_runs(line_up, top=True, cap=cap_up),
                         1) & mask & (v < 0.45)
    lash_upper = _bridge_lash_gaps(lash_upper, mask & (v < 0.45))
    # interior columns with no lash at all: where the whole eye is
    # uniformly dark (bangs shadow) the darkest-fifth rule misses a
    # stretch of the painted line -- swing eye_l lost x792-826 of
    # 789-881, so a blink would tear at the west third.  Between
    # the lash's own end columns, a column whose top run is dark
    # for this eye (median <= p75) is lash the threshold missed,
    # not skin: take its capped top run.  Exterior columns (eye
    # corners, skin) are never extended into.
    lash_cols = np.nonzero(lash_upper.any(0))[0]
    if len(lash_cols) >= 8:
        for x in range(lash_cols.min(), lash_cols.max() + 1):
            if lash_upper[:, x].any():
                continue
            col = np.nonzero(mask[:, x] & (v[:, 0] < 0.45))[0]
            if len(col) == 0:
                continue
            take = col[col < col[0] + cap_up]
            gaps = np.nonzero(np.diff(take) > 1)[0]
            if len(gaps):
                take = take[:gaps[0] + 1]
            if float(np.median(lum[take, x])) <= p75:
                lash_upper[take, x] = True
    # lower lash is fainter than upper but still a dark line:
    # p35 alone swallowed the iris bottom on clean art (blue iris
    # lum ~105 sat at p35, so lash_lower carried iris pixels and
    # blink left blue on the closed line).  Darkest fifth, or a
    # strong local line within the darkest third.
    # saturation gate: a painted iris is saturated, a lash line
    # is near-neutral dark -- without it the iris bottom edge
    # (local contrast against white) still qualified
    line_lo = mask & (v > 0.62) & ((lum <= p20)
                                   | ((local - lum > 10) & (lum <= p35)
                                      & (sat < 60)))
    lash_lower = _dilate(_cap_lash_runs(line_lo, top=False,
                                        cap=max(3, int(0.14 * height))),
                         1) & mask & (v > 0.62) & ~lash_upper
    if lash_lower.sum() < 0.02 * mask.sum():
        # shadowed painterly art: the whole eye is dark teal, the
        # strict/saturation gate finds almost no lower line (swing
        # eye_r lost it entirely and it folded into iris).  Fall
        # back to the looser darkest-third rule -- on such art
        # there is no saturated iris bottom to swallow.
        line_lo = mask & (v > 0.62) & ((lum <= p35)
                                       | (local - lum > 10))
        lash_lower = _dilate(_cap_lash_runs(
            line_lo, top=False, cap=max(3, int(0.14 * height))),
            1) & mask & (v > 0.62) & ~lash_upper
    lash_lower = _bridge_lash_gaps(lash_lower,
                                   mask & (v > 0.62) & ~lash_upper,
                                   max_gap=14)
    # interior columns with no lower lash (faint painted line under
    # bangs shadow: swing eye_r lower lash covered only the middle
    # 40 of 92 eye columns, eye_l two chunks): between the lash's
    # own end columns, take eye pixels near the interpolated lash
    # height when they are dark for this eye -- the line the
    # threshold missed, not skin/white.  Exterior never extended.
    low_cols = np.nonzero(lash_lower.any(0))[0]
    if len(low_cols) >= 8:
        cent = {int(x): float(np.nonzero(lash_lower[:, x])[0].mean())
                for x in low_cols}
        xs_sorted = sorted(cent)
        for x in range(xs_sorted[0], xs_sorted[-1] + 1):
            if lash_lower[:, x].any():
                continue
            left = max(c for c in xs_sorted if c < x)
            right = min(c for c in xs_sorted if c > x)
            y_hat = cent[left] + (cent[right] - cent[left]) \
                * (x - left) / (right - left)
            col = np.nonzero(mask[:, x] & (v[:, 0] > 0.62)
                             & ~lash_upper[:, x])[0]
            take = col[np.abs(col - y_hat) <= 2.5]
            take = take[lum[take, x] <= p35] if len(take) else take
            if len(take):
                lash_lower[take, x] = True
    rest = mask & ~lash_upper & ~lash_lower
    # brightest slice, plus genuinely low-saturation bright pixels
    # (painted eye-white on clean art is near-neutral; skin/iris are
    # saturated, shadowed "white" falls back to the percentile rule)
    white = rest & ((lum >= p88) | ((sat < 28) & (lum >= p75)))
    # consolidate: brightest-slice white comes out as scattered
    # highlight specks (swing eyes: 21-22 components, main under
    # half) -- a blink keyform squashing that tears.  Fold specks
    # into iris, then bridge short horizontal gaps the way lash
    # gaps are bridged, so white reads as one band.
    from .core import _components
    if white.any():
        comp = _components(np.zeros(lum.shape, np.int32), white)
        ids, counts = np.unique(comp[white], return_counts=True)
        # highlight specks inside the iris are not eye-white: left
        # in white they each grow a completion disc (swing eyes:
        # isolated teal discs above/beside the eye).  A real white
        # side-band is a large share of the white total; a speck
        # under 16px or 8% of white folds back into iris.
        speck = max(16, 0.08 * white.sum())
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if size < speck:
                white &= comp != cid
        white = _bridge_lash_gaps(white, rest, max_gap=6)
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


def _return_eye_top_fragments(by_name, subs, lum=None):
    """Return iris/white fragments filed above the upper lash line.

    The watershed eye mask can reach above the painted eye into
    the eyelid/bangs shadow (swing eye_l: a detached 107px iris
    component at the outer top corner and a detached 60px white
    component, 98-100% of their pixels above the lash_upper top
    edge in their columns, touching hair/face).  Left in the eye
    they squash/fade with the blink and grow completion discs
    over the eyelid.  The upper lash is the eye's top edge: a
    detached white/iris component sitting above it is eyelid,
    forehead or bangs, and moves to whichever of face/hair/brow
    it touches most -- except a wide-thin area-filled strip
    brighter than the hair it touches: that is the eyelid-shadow
    strip itself (the swing 107px fragment is the outer
    continuation of the eyelid strip the misplaced-strand pass
    already returned to face, separated from it by one strand,
    so it touches hair/brow and no face at all; most-touching
    filed it in hair_front_03 to swing with the bangs).  A dark
    wide-thin strand at hair luminance still goes to hair.
    The main component of each sub-layer and anything at/below
    the lash line never moves; every pixel moves between
    parts, none drops."""
    from .core import _components, _dilate
    lash = subs.get("lash_upper")
    if lash is None or not lash.any():
        return
    top = np.full(lash.shape[1], 10 ** 9)
    for x in range(lash.shape[1]):
        ys = np.nonzero(lash[:, x])[0]
        if len(ys):
            top[x] = ys.min()
    targets = [n for n in by_name
               if n == "face" or n.startswith(("hair", "brow"))]
    if not targets:
        return
    for suffix in ("white", "iris"):
        mask = subs.get(suffix)
        if mask is None or not mask.any():
            continue
        comp = _components(np.zeros(mask.shape, np.int32), mask)
        ids, counts = np.unique(comp[mask], return_counts=True)
        if len(ids) < 2:
            continue
        main = ids[np.argmax(counts)]
        for cid, size in zip(ids.tolist(), counts.tolist()):
            if cid == main or size < 25:
                continue
            m = comp == cid
            ys, xs = np.nonzero(m)
            if (top[xs] < 10 ** 9).mean() < 0.5:
                continue  # no lash line to judge against
            if (ys < top[xs]).mean() < 0.8:
                continue  # at/below the lash: eye detail, stays
            ring = _dilate(m, 1) & ~m
            touching = [(int((ring & by_name[n].mask).sum()), n)
                        for n in targets]
            touching = [t for t in touching if t[0] >= 5]
            if not touching:
                continue
            dest = max(touching)[1]
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            if "face" in by_name and bw >= 15 and bh <= 10 \
                    and bw >= 2.5 * bh \
                    and size >= 0.4 * bw * bh:
                # eyelid strip, not a strand: area-filled and
                # brighter than the hair it touches (a painted
                # strand sits at hair luminance)
                hair_touch = [n for _c, n in touching
                              if n.startswith("hair")]
                if lum is None or not hair_touch or float(
                        np.median(lum[m])) > min(
                        float(np.median(lum[by_name[n].mask]))
                        for n in hair_touch) + 12:
                    dest = "face"
            by_name[dest].mask |= m
            subs[suffix] = subs[suffix] & ~m
        if not subs[suffix].any():
            del subs[suffix]


def _split_mouth(mask: np.ndarray):
    """Split a painted mouth line/blob into upper/lower halves,
    per column, so the two halves read as two lip lines that can
    travel apart on ParamMouthOpenY.  A one-pixel column belongs
    to the upper line (the mouth corners).  Returns (upper, lower);
    lower may be empty for a hairline mouth."""
    upper = np.zeros_like(mask)
    lower = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    for x in range(xs.min(), xs.max() + 1) if len(xs) else []:
        col = np.nonzero(mask[:, x])[0]
        if len(col) == 0:
            continue
        if len(col) == 1:
            upper[col[0], x] = True
        else:
            cut = len(col) // 2
            upper[col[:cut], x] = True
            lower[col[cut:], x] = True
    return upper, lower


def _detect_mouth(by_name, rgba):
    """Find a confident painted mouth in the lower-centre face.

    Tutorial route (manual mesh, mouth keyforms) only works if the
    mouth is its own layer -- but forcing one out of shadowed art
    made skin patches, which is why it used to stay face-baked.
    Compromise: split only on evidence.  A candidate component
    (in ``face`` or the catch-all ``accessory``/rest slot, where a
    flat-art mouth line usually lands) must sit centred in the
    lower face, be much wider than tall, and be clearly darker or
    more saturated than the skin median.  A diagonal hair strand
    (tall), a cheek shadow (off-centre) or a faint shadowed mouth
    (low contrast) fails and stays baked -- honestly, not as a
    patch.  On success the pixels move to mouth_upper/mouth_lower
    (partition preserved) and True is returned."""
    face = by_name.get("face")
    if face is None or not face.mask.any() or rgba is None:
        return False
    if any(n in by_name for n in ("mouth", "mouth_upper",
                                  "mouth_lower", "mouth_interior")):
        return False
    from .core import Part, _components, _dilate
    fx0, fy0, fx1, fy1 = face.bbox()
    fw, fh = fx1 - fx0, fy1 - fy0
    if fw < 60 or fh < 60:
        return False
    lum = rgba[..., :3].astype(np.float32).mean(2)
    sat = rgba[..., :3].max(2).astype(np.float32) \
        - rgba[..., :3].min(2).astype(np.float32)
    skin_med = float(np.median(lum[face.mask]))
    # owners: face, the catch-all rest slot, and front hair (the
    # watershed often hands a dark mouth line to a hair cluster);
    # the shape/centre criteria below are what reject strands
    owners = [by_name[n] for n in ("face", "accessory", "hair_front",
                                   "hair_front_01", "hair_front_02",
                                   "hair_front_03")
              if by_name.get(n) is not None]
    owned = np.zeros(face.mask.shape, bool)
    for o in owners:
        owned |= o.mask
    yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
    zone = (xx >= fx0 + 0.28 * fw) & (xx <= fx0 + 0.72 * fw) \
        & (yy >= fy0 + 0.58 * fh) & (yy <= fy0 + 0.96 * fh)
    cand = owned & zone & ((lum < skin_med - 38)
                           | ((sat > 70) & (lum < skin_med - 18)))
    if cand.sum() < 24:
        return False
    comp = _components(np.zeros(lum.shape, np.int32), cand)
    best, best_score = None, -1.0
    for cid in np.unique(comp[cand]).tolist():
        m = comp == cid
        area = int(m.sum())
        if area < 24:
            continue
        ys, xs = np.nonzero(m)
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        cu = (xs.mean() - fx0) / fw
        cv = (ys.mean() - fy0) / fh
        if not (0.10 * fw <= w <= 0.48 * fw and 2 <= h <= 0.20 * fh
                and w >= 1.5 * h and 0.38 <= cu <= 0.62
                and 0.60 <= cv <= 0.94
                and area / (w * h) >= 0.08):  # sparse noise only;
                # a solid lip blob/rectangle legitimately fills ~1.0
            continue
        score = w / fw - 2.0 * abs(cu - 0.5)
        if score > best_score:
            best, best_score = m, score
    if best is None:
        return False
    # take the anti-aliased rim too, but never plain skin
    mouth = best | (_dilate(best, 1) & owned & zone
                    & ((lum < skin_med - 18) | (sat > 50)))
    upper, lower = _split_mouth(mouth)
    if upper.sum() < 12:
        return False
    for o in owners:
        o.mask &= ~mouth
    for name, m in (("mouth_lower", lower), ("mouth_upper", upper)):
        if m.any():
            part = Part(name, m, np.zeros(m.shape + (4,), np.uint8),
                        np.zeros_like(m))
            part.bleed = 3
            by_name[name] = part
    return True


def refine_to_live2d19(parts, rgba=None):
    """Refine coarse parts (auto or few-seed) toward the 19-layer
    standard, before occlusion completion: eyes/brows split left/right
    (character's own: screen-left = _r), brows carved from the face
    by anatomy fractions when absent, front hair split into
    3 strand clusters, side hair taken from hair_back's outer strips,
    collar from the body's top strip.  The nose merges back into
    ``face`` (face-baked by design).  The mouth splits into
    upper/lower when seeded explicitly or confidently detected
    (see ``_detect_mouth``); otherwise it stays baked too.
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

    def add(name, mask, bleed=None, complete_only_under=None):
        if mask is not None and mask.any() and name not in by_name:
            part = Part(name, mask, np.zeros(mask.shape + (4,), np.uint8),
                        np.zeros_like(mask))
            part.bleed = bleed
            part.complete_only_under = complete_only_under
            by_name[name] = part
            return part
        return by_name.get(name)

    # nose stays baked into the face: merge any coarse split.
    # An explicitly seeded mouth is respected (manual route): a
    # single ``mouth`` layer splits into upper/lower lip lines.
    if "face" in by_name and "nose" in by_name:
        by_name["face"].mask |= by_name.pop("nose").mask
    if "mouth" in by_name and "mouth_upper" not in by_name:
        upper, lower = _split_mouth(by_name.pop("mouth").mask)
        add("mouth_lower", lower, bleed=3)
        add("mouth_upper", upper, bleed=3)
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
        # carve brows the coarse split baked into the face (nose and
        # mouth stay in the face layer by design)
        carves = [("brow_r", (0.06, 0.14, 0.44, 0.32)),
                  ("brow_l", (0.56, 0.14, 0.94, 0.32))]
        for name, box in carves:
            if name not in by_name:
                patch = _carve(face.mask, box)
                if patch.any():
                    face.mask = face.mask & ~patch
                    add(name, patch, bleed=4)
    # confident painted mouth -> upper/lower layers, before the
    # face-strand cleanup can steal its dark line into front hair
    if rgba is not None:
        _detect_mouth(by_name, rgba)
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
            _return_eye_top_fragments(
                by_name, subs,
                rgba[..., :3].astype(np.float32).mean(2))
            if len(subs) == 1 and "iris" in subs:
                part.name = f"{eye}_iris"
                by_name[part.name] = by_name.pop(eye)
                continue
            del by_name[eye]
            for suffix, mask in subs.items():
                # completion stays inside the eye: white completes
                # only under its own iris/lashes (unrestricted it
                # grew discs under front hair), iris only under
                # the lashes, and lashes do not complete at all --
                # the painted line itself travels on blink, an
                # invented fringe around it only fragments.
                policy = {
                    "white": (5, (f"{eye}_iris", f"{eye}_lash_upper",
                                  f"{eye}_lash_lower")),
                    "iris": (3, (f"{eye}_lash_upper",
                                 f"{eye}_lash_lower")),
                }.get(suffix, (0, ()))
                add(f"{eye}_{suffix}", mask, bleed=policy[0],
                    complete_only_under=policy[1])
    order = {name: i for i, name in enumerate(LIVE2D19_PARTS)}
    # optional mouth sits over the face, under side/front hair
    for extra in ("mouth_interior", "mouth_lower", "mouth_upper",
                  "mouth"):
        order[extra] = order["brow_l"] + 0.5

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
    # destination rows extend past the source bbox by the travel,
    # so a lip/lash moving out of its painted box is not clipped
    grow = int(np.ceil(abs(dy))) + int((y1 - y0)
                                       * max(0.0, scale_y - 1)) + 1
    rows = np.arange(max(0, y0 - grow),
                     min(layer.shape[0], y1 + grow))
    src = np.round(anchor_y + (rows - dy - anchor_y)
                   / max(scale_y, 0.02)).astype(int)
    ok = (src >= y0) & (src < y1)
    out[rows[ok], x0:x1] = layer[src[ok], x0:x1]
    return out


def _eye_geometry(parts):
    eye_geo = {}
    for eye in ("eye_r", "eye_l"):
        subs = [p for p in parts if p.name == eye
                or p.name.startswith(eye + "_")]
        ys = [np.nonzero(p.mask)[0] for p in subs if p.mask.any()]
        if ys:
            ys = np.concatenate(ys)
            eye_geo[eye] = (ys.min(), ys.max())
    return eye_geo


def _blink_layer(p, eye_geo, openness: float) -> np.ndarray:
    """One part's layer at a blink openness (non-eye parts pass
    through; lash edge fringe is dropped, see render_blink)."""
    layer = p.rgba
    if "_lash_" in p.name and p.edge_mask is not None \
            and p.edge_mask.any():
        layer = layer.copy()
        layer[p.edge_mask] = 0
    for eye, (top, bottom) in eye_geo.items():
        if p.name != eye and not p.name.startswith(eye + "_"):
            continue
        height = max(1, bottom - top)
        anchor = bottom - 0.08 * height   # lower lash line
        if p.name.endswith("_lash_upper"):
            ys = np.nonzero(p.mask)[0]
            centroid = ys.mean() if len(ys) else top
            layer = _warp_eye_layer(
                layer, (1 - openness) * (anchor - centroid),
                0.65 + 0.35 * openness, anchor)
        elif p.name.endswith("_lash_lower"):
            layer = _warp_eye_layer(
                layer, -(1 - openness) * 0.10 * height, 1.0, anchor)
        else:  # white / iris / whole eye: squash to the anchor
            layer = _warp_eye_layer(layer, 0.0, max(openness, 0.02),
                                    anchor)
            # Cubism clips iris to the closing white shape; fade
            # the squashed layers over the last 40% of closing so
            # shut = skin (face completion lid) + lash line only.
            if openness < 0.4:
                layer = layer.copy()
                layer[..., 3] = (layer[..., 3].astype(np.float32)
                                 * (openness / 0.4)).astype(np.uint8)
        break
    return layer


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
    eye_geo = _eye_geometry(parts)
    for p in parts:
        layer = _blink_layer(p, eye_geo, openness)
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


# ------------------------------------------------------------ sway demo
# AE puppet-pin workflow (PS split -> AE pins at root/mid/tip,
# keyframes ~1s apart, loopOut("pingpong") + easy ease, keyframes
# offset per strand for delay, extra pins where nothing should move)
# expressed as a displacement field per part:
#   dx(y) = amp * v**gamma * sin(2*pi*phase - lag - travel*v)
# v = 0 at the part's top (root pin, fixed) to 1 at its bottom
# (tip pin, full amplitude); gamma is AutoSway's roundness (how
# late along the strand the bend arrives); lag offsets whole
# strands against each other; travel makes the phase itself run
# root->tip, so the bend travels down the strand instead of the
# strand swinging as a rigid board -- that travelling wave plus
# per-strand lag is what reads as fluid hair.  Sampling the sine
# is exactly pingpong + easy ease: velocity is zero at both
# extremes, maximal mid-swing, and phase 0 == phase 1, so the
# loop is seamless.  A small quarter-phase vertical bob makes
# tips trace a shallow ellipse instead of a straight line.
# Inverse-mapped bilinear sampling of premultiplied RGBA: the
# field is smooth and small against part height, so no fold,
# no holes, no popping between frames.

# (prefix, amp_frac of min(w,h), lag rad, gamma/roundness,
#  travel rad root->tip, mode) -- first match wins, longest first
_SWAY_RULES = (
    ("background", 0.0, 0.0, 1.0, 0.0, "static"),
    ("hair_front_01", 0.0090, 0.55, 1.5, 0.9, "strand"),
    ("hair_front_02", 0.0085, 0.80, 1.5, 0.9, "strand"),
    ("hair_front_03", 0.0090, 1.05, 1.5, 0.9, "strand"),
    ("hair_front", 0.0090, 0.80, 1.5, 0.9, "strand"),
    ("hair_side_r", 0.0140, 0.35, 1.6, 1.1, "strand"),
    ("hair_side_l", 0.0140, 0.65, 1.6, 1.1, "strand"),
    ("hair_side", 0.0140, 0.50, 1.6, 1.1, "strand"),
    ("hair_back", 0.0120, 0.15, 1.7, 1.2, "strand"),
    ("skirt", 0.0160, 0.45, 1.4, 0.7, "skirt"),
    ("body", 0.0050, 0.10, 1.2, 0.3, "strand"),
    ("collar", 0.0015, 0.10, 1.0, 0.1, "strand"),
    ("accessory", 0.0070, 0.30, 1.3, 0.8, "strand"),
    ("face", 0.0012, 0.0, 1.0, 0.0, "head"),
    ("eye", 0.0012, 0.0, 1.0, 0.0, "head"),
    ("brow", 0.0012, 0.0, 1.0, 0.0, "head"),
    ("mouth", 0.0012, 0.0, 1.0, 0.0, "head"),
)
_SWAY_DEFAULT = ("", 0.0020, 0.30, 1.3, 0.5, "strand")


def _sway_rule(name: str):
    for rule in _SWAY_RULES:
        if name == rule[0] or name.startswith(rule[0] + "_"):
            return rule
    return _SWAY_DEFAULT


def sway_plan(parts) -> dict:
    """Per-part puppet-pin sway plan (the AE/AutoSway settings):
    pins at root/mid/tip, amplitude as a fraction of canvas size,
    lag/travel phase offsets, roundness.  ``render_sway`` executes
    exactly this plan; in AE/Cubism it maps to pins + pingpong
    keyframes offset by lag, or physics groups per hair mass."""
    plan = {}
    for p in parts:
        _, amp, lag, gamma, travel, mode = _sway_rule(p.name)
        plan[p.name] = {
            "mode": mode,
            "pins_v": [0.0, 0.5, 1.0] if mode != "static" else [],
            "amp_frac": amp, "lag_rad": lag, "roundness": gamma,
            "travel_rad": travel,
        }
    return {
        "note": "Puppet-pin sway: root pin fixed, tip pin full "
                "amplitude, mid pin eases the bend (roundness). "
                "Motion is pingpong with easy ease (sine-sampled, "
                "velocity zero at extremes, seamless loop); lag "
                "offsets strands, travel runs the phase root->tip "
                "so bends travel instead of swinging rigid. "
                "Head parts share one rigid field so face/eyes/"
                "brows never tear apart. Demo renderer only; "
                "Cubism keyforms/physics remain manual.",
        "period_s": 2.0,
        "parts": plan,
    }


def _sway_field(part, shape, phase: float, box=None):
    """(dx, dy, crop_box) displacement for one part at ``phase``
    (cycles, wraps), or None for a static part.  dx/dy are float32
    arrays over the crop box (bbox + amplitude margin)."""
    _, amp_frac, lag, gamma, travel, mode = _sway_rule(part.name)
    h, w = shape
    amp = amp_frac * min(w, h)
    if mode == "static" or amp < 0.05:
        return None
    x0, y0, x1, y1 = part.bbox()
    if x1 <= x0 or y1 <= y0:
        return None
    if box is None:
        margin = int(np.ceil(amp * 1.3)) + 2
        cx0, cy0 = max(0, x0 - margin), max(0, y0 - margin)
        cx1, cy1 = min(w, x1 + margin), min(h, y1 + margin)
    else:   # caller widened the crop (overall blink travel)
        cx0, cy0, cx1, cy1 = box
    ys = np.arange(cy0, cy1, dtype=np.float32)
    xs = np.arange(cx0, cx1, dtype=np.float32)
    theta = 2 * np.pi * (phase % 1.0) - lag
    if mode == "head":
        # one rigid field from canvas coords: every head part gets
        # identical dx(y), so the face cannot tear from the eyes
        dx = amp * np.sin(theta) \
            + 0.0015 * min(w, h) * np.sin(theta) * (ys / h - 0.35)
        dy = 0.35 * amp * np.cos(theta) * np.ones_like(ys)
        dx = np.repeat(dx[:, None], len(xs), axis=1)
        dy = np.repeat(dy[:, None], len(xs), axis=1)
    else:
        v = np.clip((ys - y0) / max(1.0, float(y1 - y0)), 0.0, 1.0)
        weight = v ** gamma
        wave = theta - travel * v
        dx_row = amp * weight * np.sin(wave)
        dy_row = 0.18 * amp * weight * np.cos(wave)
        dx = np.repeat(dx_row[:, None], len(xs), axis=1)
        dy = np.repeat(dy_row[:, None], len(xs), axis=1)
        if mode == "skirt":
            # hem ripple: a gentle x-wave so the skirt edge does
            # not translate as one rigid bar
            cx = 0.5 * (x0 + x1)
            ripple = 0.22 * amp * (v ** 2)[:, None] * np.sin(
                wave[:, None] + (xs[None, :] - cx)
                / max(1.0, float(x1 - x0)) * 2.2)
            dx = dx + ripple
    return dx.astype(np.float32), dy.astype(np.float32), (cx0, cy0, cx1, cy1)


def _warp_premult(premult: np.ndarray, dx, dy, box) -> np.ndarray:
    """Bilinear inverse warp of a premultiplied RGBA float crop
    whose top-left sits at ``box``[:2] on the canvas; returns the
    warped crop (same box)."""
    cx0, cy0, cx1, cy1 = box
    h, w = premult.shape[:2]
    src_x = np.arange(cx1 - cx0, dtype=np.float32)[None, :] - dx
    src_y = np.arange(cy1 - cy0, dtype=np.float32)[:, None] - dy
    x_lo = np.floor(src_x).astype(np.int32)
    y_lo = np.floor(src_y).astype(np.int32)
    fx = (src_x - x_lo)[..., None]
    fy = (src_y - y_lo)[..., None]
    x_lo_c = np.clip(x_lo, 0, w - 1)
    x_hi_c = np.clip(x_lo + 1, 0, w - 1)
    y_lo_c = np.clip(y_lo, 0, h - 1)
    y_hi_c = np.clip(y_lo + 1, 0, h - 1)
    inside = ((src_x >= -0.5) & (src_x <= w - 0.5)
              & (src_y >= -0.5) & (src_y <= h - 0.5))[..., None]
    top = premult[y_lo_c, x_lo_c] * (1 - fx) \
        + premult[y_lo_c, x_hi_c] * fx
    bot = premult[y_hi_c, x_lo_c] * (1 - fx) \
        + premult[y_hi_c, x_hi_c] * fx
    return (top * (1 - fy) + bot * fy) * inside


def _extend_backdrop(premult: np.ndarray, band: int = 512) -> np.ndarray:
    """Grow a backdrop layer to the full canvas (nearest-colour
    propagation, invented pixels) so parts swaying away from
    their painted position reveal backdrop, not transparency.
    The split only completes the background a bleed-width under
    the character; skirt/hair tips travel further, and the reveal
    zone can sit deep inside the silhouette.  Exponential steps
    (1, 2, 4, ... px): the visible band near the painted edge is
    filled first from its true neighbours, deeper pixels inherit
    propagated colour.  Sway-render only -- PSD/manifest layers
    are untouched."""
    out = premult.copy()
    known = out[..., 3] > 200
    if known.all() or not known.any():
        return out
    offset = 1
    while offset <= band and not known.all():
        acc = np.zeros_like(out[..., :3])
        cnt = np.zeros(known.shape, np.float32)
        for dy, dx in ((offset, 0), (-offset, 0),
                       (0, offset), (0, -offset)):
            src_k = np.roll(known, (dy, dx), axis=(0, 1))
            src_c = np.roll(out[..., :3], (dy, dx), axis=(0, 1))
            if dy > 0:
                src_k[:dy, :] = False
            elif dy < 0:
                src_k[dy:, :] = False
            if dx > 0:
                src_k[:, :dx] = False
            elif dx < 0:
                src_k[:, dx:] = False
            acc += src_c * src_k[..., None]
            cnt += src_k
        frontier = ~known & (cnt > 0)
        if frontier.any():
            out[..., :3][frontier] = acc[frontier] / cnt[frontier][:, None]
            out[..., 3][frontier] = 255.0
            known |= frontier
        offset *= 2
    return out


def _prepare_sway(parts):
    """Precompute premultiplied crops once per pack: a 48-frame GIF
    then warps/composites only each part's bbox+margin instead of
    re-premultiplying 22 full-canvas layers per frame."""
    h, w = parts[0].rgba.shape[:2]
    prepared = []
    for part in parts:
        if part.name == "background":
            a = part.rgba[..., 3:4].astype(np.float32) / 255.0
            premult = np.concatenate(
                [part.rgba[..., :3].astype(np.float32) * a,
                 a * 255.0], axis=2)
            prepared.append((part, _extend_backdrop(premult),
                             (0, 0, w, h), True))
            continue
        field = _sway_field(part, (h, w), 0.0)
        if field is None:
            box = part.bbox()
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
        else:
            box = field[2]
        cx0, cy0, cx1, cy1 = box
        crop = part.rgba[cy0:cy1, cx0:cx1]
        a = crop[..., 3:4].astype(np.float32) / 255.0
        premult = np.concatenate(
            [crop[..., :3].astype(np.float32) * a, a * 255.0], axis=2)
        prepared.append((part, premult, box, field is None))
    return prepared


def _render_prepared(prepared, shape, phase: float) -> np.ndarray:
    h, w = shape
    canvas = np.zeros((h, w, 4), np.float32)  # premultiplied
    for i, (part, premult, box, static) in enumerate(prepared):
        if static:
            if i == 0 and box == (0, 0, w, h):
                canvas[:] = premult
                continue
            crop = premult
        else:
            dx, dy, _ = _sway_field(part, shape, phase, box=box)
            crop = _warp_premult(premult, dx, dy, box)
        cx0, cy0, cx1, cy1 = box
        dst = canvas[cy0:cy1, cx0:cx1]
        alpha = crop[..., 3:4] / 255.0
        dst[..., :3] = crop[..., :3] + dst[..., :3] * (1 - alpha)
        dst[..., 3:4] = crop[..., 3:4] + dst[..., 3:4] * (1 - alpha)
    out = np.zeros((h, w, 4), np.float32)
    alpha = canvas[..., 3] / 255.0
    nz = alpha > 1e-4
    out[..., :3][nz] = canvas[..., :3][nz] / alpha[nz][:, None]
    out[..., 3] = canvas[..., 3]
    return np.clip(out, 0, 255).astype(np.uint8)


def render_sway(parts, phase: float = 0.0) -> np.ndarray:
    """Composite the pack at sway ``phase`` (cycles; 0 == 1, so a
    GIF of phases i/N loops seamlessly).  Hair strands lag each
    other and bend root->tip, skirt hem ripples, body/arms drift
    a little, head moves as one rigid piece, background is still.
    Returns RGBA uint8."""
    return _render_prepared(_prepare_sway(parts),
                            parts[0].rgba.shape[:2], phase)


def write_sway_gif(parts, out_path, frames: int = 48,
                   duration_ms: int = 42,
                   max_width: int = 512) -> list[float]:
    """Seamless sway loop GIF: ``frames`` phases i/frames at
    ~24fps over one 2s pingpong period (tutorial keyframes sit
    ~1s apart each way).  Phase 1 is never written -- it equals
    phase 0, which is what makes the loop jump-free."""
    from PIL import Image
    prepared = _prepare_sway(parts)
    shape = parts[0].rgba.shape[:2]
    phases = [i / frames for i in range(frames)]
    imgs = []
    for phase in phases:
        im = Image.fromarray(_render_prepared(prepared, shape, phase))
        if im.width > max_width:
            im = im.resize((max_width,
                            int(im.height * max_width / im.width)),
                           Image.LANCZOS)
        imgs.append(im.convert("RGB"))
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:],
                 duration=duration_ms, loop=0, optimize=True)
    return phases


# ------------------------------------------------------- overall demo
# The whole character at once: sway (hair lag/travel, skirt hem
# ripple, chain/accessory swing, body drift, rigid head) and the
# blink keyform running in the same frames, on one timeline.
# Separate blink/sway GIFs each freeze the other system, which
# reads as "only the eyes move" / "the face is a statue"; a real
# Live2D idle runs physics + EyeBlink together.  Timeline: one
# 4s loop = two 2s sway pingpong cycles + one blink (close fast,
# hold, open slower) placed off the sway extremes; openness is
# 1 at both loop ends and sway phase is integral there, so the
# loop is seamless.

def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def blink_openness(t: float) -> float:
    """Eye openness over one overall loop (t in cycles, wraps):
    open, one blink at t=0.55..0.68 (close 0.55-0.59, hold to
    0.62, open 0.62-0.68), open again -- 1 at t=0 and t=1."""
    t = t % 1.0
    if t < 0.55 or t >= 0.68:
        return 1.0
    if t < 0.59:
        return 1.0 - _smoothstep((t - 0.55) / 0.04)
    if t < 0.62:
        return 0.0
    return _smoothstep((t - 0.62) / 0.06)


def _premult_crop(layer, box):
    cx0, cy0, cx1, cy1 = box
    crop = layer[cy0:cy1, cx0:cx1]
    a = crop[..., 3:4].astype(np.float32) / 255.0
    return np.concatenate(
        [crop[..., :3].astype(np.float32) * a, a * 255.0], axis=2)


def _prepare_overall(parts):
    """Sway-prepared pack with eye-part crops widened to the whole
    eye box: the travelling upper lash leaves its own painted
    bbox on the way to the lower lash line and must not clip."""
    prepared = _prepare_sway(parts)
    eye_geo = _eye_geometry(parts)
    h, w = parts[0].rgba.shape[:2]
    for i, (part, premult, box, static) in enumerate(prepared):
        eye = next((e for e in eye_geo
                    if part.name == e
                    or part.name.startswith(e + "_")), None)
        if eye is None:
            continue
        subs = [p for p in parts if p.name == eye
                or p.name.startswith(eye + "_")]
        boxes = [p.bbox() for p in subs]
        x0 = max(0, min(b[0] for b in boxes) - 4)
        y0 = max(0, min(b[1] for b in boxes) - 4)
        x1 = min(w, max(b[2] for b in boxes) + 4)
        y1 = min(h, max(b[3] for b in boxes) + 4)
        box = (x0, y0, x1, y1)
        prepared[i] = (part, _premult_crop(part.rgba, box), box,
                       static)
    return prepared, eye_geo


def _render_overall_prepared(prepared, eye_geo, shape, t: float):
    """Frame at loop time t: sway phase 2t (two pingpong cycles
    per loop), blink openness from the loop timeline.  Eye layers
    are blink-warped first, then carried by the rigid head sway
    field with the rest of the head -- no tearing."""
    openness = blink_openness(t)
    if openness >= 0.999:
        return _render_prepared(prepared, shape, 2 * t)
    frame = list(prepared)
    for i, (part, premult, box, static) in enumerate(prepared):
        if any(part.name == e or part.name.startswith(e + "_")
               for e in eye_geo):
            layer = _blink_layer(part, eye_geo, openness)
            frame[i] = (part, _premult_crop(layer, box), box, static)
    return _render_prepared(frame, shape, 2 * t)


def render_overall(parts, t: float = 0.0) -> np.ndarray:
    """Composite the whole idle at loop time ``t`` (cycles;
    t=0 == t=1): hair/skirt/chain sway plus the blink, together.
    Returns RGBA uint8."""
    prepared, eye_geo = _prepare_overall(parts)
    return _render_overall_prepared(
        prepared, eye_geo, parts[0].rgba.shape[:2], t)


def write_overall_gif(parts, out_path, frames: int = 96,
                      duration_ms: int = 42,
                      max_width: int = 512) -> list[float]:
    """Seamless overall idle GIF: ``frames`` samples of one 4s
    loop at ~24fps -- two sway pingpong cycles (hair lag/travel,
    skirt ripple, chain swing) with one blink inside it.  Frame
    at t=1 is never written; it equals t=0."""
    from PIL import Image
    prepared, eye_geo = _prepare_overall(parts)
    shape = parts[0].rgba.shape[:2]
    times = [i / frames for i in range(frames)]
    imgs = []
    for t in times:
        im = Image.fromarray(
            _render_overall_prepared(prepared, eye_geo, shape, t))
        if im.width > max_width:
            im = im.resize((max_width,
                            int(im.height * max_width / im.width)),
                           Image.LANCZOS)
        imgs.append(im.convert("RGB"))
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:],
                 duration=duration_ms, loop=0, optimize=True)
    return times


# ------------------------------------------- parameter / physics generation

def _mask_anchors(mask: np.ndarray) -> dict:
    """Measured anchor points of a part mask, canvas coords:
    left/right extremes (median y there), top/bottom extremes
    (median x there) and the centroid.  These are the points a
    manual mesh / deform path is traced through in Cubism."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {}
    def pt(x, y):
        return [int(round(float(x))), int(round(float(y)))]
    return {
        "left": pt(xs.min(), np.median(ys[xs == xs.min()])),
        "right": pt(xs.max(), np.median(ys[xs == xs.max()])),
        "top": pt(np.median(xs[ys == ys.min()]), ys.min()),
        "bottom": pt(np.median(xs[ys == ys.max()]), ys.max()),
        "centre": pt(xs.mean(), ys.mean()),
    }


def _mesh_budget(name: str, w: int, h: int) -> dict:
    """Sparse manual-mesh budget for one part.

    The tutorial rule is *manual* mesh: trace the outline point by
    point, close it, never auto-mesh (auto grids tear on thin
    features and bloat simple models).  Density follows the part,
    capped hard so a beginner/low-end model stays light: thin
    features (lash/brow/mouth) get a 2-row strip denser at the
    corners, the face a modest grid, everything else coarse.
    Vertex counts are the grid estimate, not a generated mesh."""
    thin = any(k in name for k in ("lash", "brow", "mouth"))
    if thin:
        cols = int(min(8, max(4, round(w / 18))))
        rows = 2
    elif name == "face":
        cols = int(min(8, max(4, round(w / 36))))
        rows = int(min(8, max(4, round(h / 36))))
    elif name.startswith("eye"):
        cols = int(min(7, max(4, round(w / 20))))
        rows = int(min(5, max(3, round(h / 20))))
    else:
        cols = int(min(6, max(3, round(w / 64))))
        rows = int(min(6, max(3, round(h / 64))))
    return {"mode": "manual_outline", "grid_cols": cols,
            "grid_rows": rows,
            "vertex_estimate": (cols + 1) * (rows + 1)}


def rig_plan(parts) -> dict:
    """Facial rigging plan, tutorial route, low-end friendly.

    Manual outline mesh (no auto mesh), *two* eye-open keyforms
    (ParamEye*Open 0 and 1) and *three* mouth-open keyforms
    (ParamMouthOpenY 0 / 0.5 / 1 -- the half-open keyform is what
    stops lip lines flipping through each other mid-motion),
    deform paths at moderate width/hardness scaled to the part
    (the tutorial's width-200/hardness-50 is for its canvas; on a
    small mouth that width would drag half the face).  Anchors are
    measured from the actual masks: mouth deform path runs through
    left corner / centre / right corner (3 points), the closed-eye
    arc through inner corner / centre / outer corner.  A plan
    only -- meshes and keyforms are built in Cubism Editor."""
    by_name = {p.name: p for p in parts}
    names = [p.name for p in parts]
    mesh = {}
    for p in parts:
        if p.name == "background" or not p.mask.any():
            continue
        x0, y0, x1, y1 = p.bbox()
        mesh[p.name] = _mesh_budget(p.name, max(1, x1 - x0),
                                    max(1, y1 - y0))
    eyes = {}
    for eye in ("eye_r", "eye_l"):
        subs = [p for p in parts if p.name == eye
                or p.name.startswith(eye + "_")]
        if not subs:
            continue
        union = np.zeros_like(subs[0].mask)
        for p in subs:
            union |= p.mask
        a = _mask_anchors(union)
        x0, _, x1, _ = subs[0].bbox()
        width = max(p.bbox()[2] for p in subs) \
            - min(p.bbox()[0] for p in subs)
        # character's own sides: eye_r is screen-left, so its inner
        # corner (toward the nose) is the screen-right extreme
        inner, outer = (a["right"], a["left"]) if eye == "eye_r" \
            else (a["left"], a["right"])
        eyes[eye] = {
            "parameter": "ParamEyeROpen" if eye == "eye_r"
                         else "ParamEyeLOpen",
            "keyform_values": [0, 1],
            "qa_check_values": [0, 0.25, 0.5, 0.75, 1],
            "deform_path_anchors": {"inner_corner": inner,
                                    "centre": a["centre"],
                                    "outer_corner": outer},
            "deform_path": {
                "width_px": int(min(200, max(18, round(0.55 * width)))),
                "hardness": 50,
                "note": "moderate: scaled to the eye, not copied "
                        "from a larger canvas"},
            "layers": [p.name for p in subs],
        }
    mouth_layers = [n for n in ("mouth_interior", "mouth_lower",
                                "mouth_upper", "mouth") if n in by_name]
    if mouth_layers:
        union = np.zeros_like(by_name[mouth_layers[0]].mask)
        for n in mouth_layers:
            union |= by_name[n].mask
        a = _mask_anchors(union)
        width = a["right"][0] - a["left"][0] + 1
        mouth = {
            "status": "split",
            "layers": mouth_layers,
            "parameters": ["ParamMouthOpenY", "ParamMouthForm"],
            "keyform_values": {"ParamMouthOpenY": [0, 0.5, 1],
                               "ParamMouthForm": [-1, 0, 1]},
            "qa_check_values": [0, 0.25, 0.5, 0.75, 1],
            "deform_path_anchors": {"left_corner": a["left"],
                                    "centre": a["centre"],
                                    "right_corner": a["right"]},
            "deform_path": {
                "width_px": int(min(200, max(18, round(0.55 * width)))),
                "hardness": 50,
                "note": "moderate: scaled to the mouth; too wide "
                        "drags the cheeks, too narrow creases"},
            "motion": "OpenY 0->0.5->1: upper lip rises a little, "
                      "lower lip drops more, corners stay near the "
                      "anchors; Form -1/0/1 (frown/neutral/smile) "
                      "checked at OpenY 0 and 1. "
                      + ("Interior layer scales open between them."
                         if "mouth_interior" in mouth_layers else
                         "No interior was painted, so opening "
                         "reveals completed face skin -- paint a "
                         "mouth_interior layer if a dark open mouth "
                         "is needed; none is invented here."),
        }
    else:
        mouth = {
            "status": "face_baked",
            "layers": [],
            "note": "No confident painted mouth was found, so none "
                    "was forced out (a skin patch keyforms worse "
                    "than a baked mouth). Seed mouth_upper/"
                    "mouth_lower explicitly to split it; then use "
                    "three OpenY keyforms (0/0.5/1) and a moderate "
                    "deform path through the mouth corners.",
        }
    return {
        "note": "Manual-mesh facial rig plan: trace each outline "
                "by hand and close the mesh (no auto mesh), lock "
                "the default form before keyforming, keep density "
                "at the corners/lash line and sparse in the "
                "middle. Two eye keyforms, three mouth keyforms, "
                "moderate deform paths. Plan only -- ArtMesh and "
                "keyforms are Cubism Editor work, no .moc3.",
        "mesh": mesh,
        "mesh_vertex_estimate_total": sum(
            m["vertex_estimate"] for m in mesh.values()),
        "eyes": eyes,
        "mouth": mouth,
    }


def render_mouth(parts, openness: float = 0.0) -> np.ndarray:
    """Composite the pack at a mouth openness (0 closed, 1 open).

    Approximation of the ParamMouthOpenY keyforms for checking the
    split: upper lip rises a little, lower lip drops more (the
    0 / 0.5 / 1 keyform spacing), an interior layer if present
    stretches between them.  With no mouth layers the composite is
    unchanged -- a baked mouth does not move, and this does not
    pretend otherwise.  Returns RGBA uint8."""
    openness = float(min(1.0, max(0.0, openness)))
    h, w = parts[0].rgba.shape[:2]
    mouth = [p for p in parts if p.name.startswith("mouth")]
    span = 0.0
    if mouth:
        ys = np.concatenate([np.nonzero(p.mask)[0] for p in mouth
                             if p.mask.any()])
        if len(ys):
            span = max(6.0, float(ys.max() - ys.min()))
    canvas = np.zeros((h, w, 4), np.float32)
    for p in parts:
        layer = p.rgba
        if span and p.name == "mouth_upper":
            layer = _warp_eye_layer(layer, -0.35 * span * openness,
                                    1.0, 0.0)
        elif span and p.name in ("mouth_lower", "mouth"):
            layer = _warp_eye_layer(layer, 0.65 * span * openness,
                                    1.0, 0.0)
        elif span and p.name == "mouth_interior":
            ys = np.nonzero(p.mask)[0]
            centre = float(ys.mean()) if len(ys) else 0.0
            layer = _warp_eye_layer(layer, 0.15 * span * openness,
                                    1.0 + 0.8 * openness, centre)
        a = layer[..., 3:4].astype(np.float32) / 255.0
        canvas[..., :3] = layer[..., :3] * a + canvas[..., :3] * (1 - a)
        canvas[..., 3:4] = a * 255 + canvas[..., 3:4] * (1 - a)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def write_mouth_gif(parts, out_path, max_width: int = 640) -> list[float]:
    """Mouth open/close demo GIF through the three keyform values
    0 -> 0.5 -> 1 -> 0.5 -> 0.  Demo only -- real mouth motion is
    the Cubism ParamMouthOpenY keyforms."""
    from PIL import Image
    seq = [(0.0, 600), (0.25, 90), (0.5, 160), (0.75, 90),
           (1.0, 500), (0.75, 90), (0.5, 160), (0.25, 90),
           (0.0, 600)]
    frames = []
    for openness, _ in seq:
        im = Image.fromarray(render_mouth(parts, openness))
        if im.width > max_width:
            im = im.resize((max_width,
                            int(im.height * max_width / im.width)),
                           Image.LANCZOS)
        frames.append(im.convert("RGB"))
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=[d for _, d in seq], loop=0)
    return [o for o, _ in seq]


def parameters_config(parts) -> dict:
    """Standard parameter plan + deformer hierarchy + per-part bindings.
    A plan only: keyforms are built manually in Cubism Editor."""
    names = [p.name for p in parts]
    def pick(*prefixes):
        return [n for n in names if any(n == p or n.startswith(p + "_")
                                        for p in prefixes)]
    head = pick("face", "eye", "brow", "mouth")
    hair = pick("hair_front", "hair_side", "hair_back")
    body = [n for n in names if n not in head + hair + ["background"]]
    has_mouth = any(n.startswith("mouth") for n in names)
    extra = (("ParamMouthOpenY", 0, 1, 0),
             ("ParamMouthForm", -1, 1, 0)) if has_mouth else ()
    return {
        "note": "Parameter plan only; ArtMesh, deformer keyforms and "
                "rigging must be built manually in Cubism Editor. "
                "No .moc3 exists. Left/right is the character's own. "
                "Nose is face-baked. Mouth parameters appear only "
                "when a mouth layer was actually split (see "
                "rig_plan.mouth).",
        "parameters": [{"id": pid, "min": lo, "max": hi, "default": d}
                       for pid, lo, hi, d in STANDARD_PARAMETERS + extra],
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
        "rig_plan": rig_plan(parts),
        "sway_plan": sway_plan(parts),
        "missing_standard_parts": missing_standard_parts(parts),
        "qa_unverified": ["face X/Y/Z keyforms", "blink/brow/mouth keyforms",
                          "manual mesh tracing in Cubism",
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
