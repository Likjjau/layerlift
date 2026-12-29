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

# which parameters each part is expected to be keyformed against in Cubism
_PART_BINDINGS = {
    "eye_r": ["ParamEyeROpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
    "eye_l": ["ParamEyeLOpen", "ParamEyeBallX", "ParamEyeBallY", "ParamAngleX", "ParamAngleY"],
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
                "radius": max(14, int(0.14 * fw)),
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
         "radius": max(12, int(0.11 * fw)),
         "strokes": [[F(0.42, 0.81), F(0.5, 0.79), F(0.58, 0.81)]]},
        {"name": "mouth_lower", "points": [F(0.5, 0.87)], "bleed": 4,
         "radius": max(12, int(0.11 * fw)),
         "strokes": [[F(0.42, 0.87), F(0.5, 0.89), F(0.58, 0.87)]]},
        {"name": "hair_side_r", "radius": max(30, int(0.26 * fw)),
         "points": [F(-0.05, 0.35), F(-0.03, 0.85)],
         "strokes": [[F(-0.05, 0.25), F(-0.03, 0.85)]]},
        {"name": "hair_side_l", "radius": max(30, int(0.26 * fw)),
         "points": [F(1.05, 0.35), F(1.03, 0.85)],
         "strokes": [[F(1.05, 0.25), F(1.03, 0.85)]]},
        {"name": "hair_front_01", "points": [F(0.18, 0.02), F(0.14, 0.16)]},
        {"name": "hair_front_02", "points": [F(0.50, -0.02), F(0.50, 0.12)]},
        {"name": "hair_front_03", "points": [F(0.82, 0.02), F(0.86, 0.16)]},
    ]
    if include_background:
        seeds.append({"name": "accessory",
                      "points": [P(0.92 * width, 0.10 * height)],
                      "radius": max(18, int(0.035 * width))})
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


def refine_to_live2d19(parts):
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
    order = {name: i for i, name in enumerate(LIVE2D19_PARTS)}
    out = sorted(by_name.values(),
                 key=lambda p: (order.get(p.name, len(order)), p.name))
    out = [p for p in out if p.mask.any()]
    for i, p in enumerate(out):
        p.order = i
    return out


def missing_standard_parts(parts) -> list[str]:
    have = {p.name for p in parts}
    return [n for n in LIVE2D19_PARTS if n not in have]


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
