import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from layerlift import auto_segment, seed_segment, decompose, write_pack, read_psd_layers  # noqa: E402
from make_demo import draw_character  # noqa: E402

SEEDS = [
    {"name": "hair_back", "points": [[165, 350], [315, 350]]},
    {"name": "legs", "points": [[220, 550], [263, 550]]},
    {"name": "dress", "points": [[240, 450]]},
    {"name": "face", "points": [[240, 235]]},
    {"name": "eyes", "points": [[216, 182], [266, 182]]},
    {"name": "hair_front", "points": [[240, 105], [175, 220], [305, 220]]},
]


@pytest.fixture(scope="module")
def rgba():
    return np.asarray(draw_character()).copy()


def test_seed_segment_recovers_parts(rgba):
    parts = seed_segment(rgba, SEEDS)
    names = [p.name for p in parts]
    assert names[:6] == [s["name"] for s in SEEDS]
    for p in parts[:6]:
        assert p.original_px > 300, p.name


def test_seed_on_transparency_raises(rgba):
    with pytest.raises(ValueError):
        seed_segment(rgba, [{"name": "x", "points": [[5, 5]]}])


def test_auto_segment_finds_regions(rgba):
    parts = auto_segment(rgba, max_parts=16, colors=12)
    assert 4 <= len(parts) <= 16
    covered = sum(p.original_px for p in parts)
    assert covered > 0.85 * (rgba[..., 3] > 16).sum()


def test_auto_segment_rejects_opaque_empty():
    with pytest.raises(ValueError):
        auto_segment(np.zeros((40, 40, 4), np.uint8))


def test_completion_fills_under_front_hair(rgba):
    parts = decompose(rgba, seeds=SEEDS, bleed=18)
    face = next(p for p in parts if p.name == "face")
    assert face.completed_px > 100            # forehead under bangs invented
    assert not (face.completed_mask & face.mask).any()  # never overwrites original
    front = parts[-1]
    assert front.completed_px == 0             # front-most part has nothing over it


def test_original_pixels_untouched(rgba):
    # RGB of original pixels is exact; guided edge refinement may only
    # soften alpha in the edge band, interior alpha stays 255
    from layerlift.core import _erode
    parts = decompose(rgba, seeds=SEEDS)
    for p in parts:
        assert (p.rgba[p.mask][:, :3] == rgba[p.mask][:, :3]).all()
        interior = _erode(p.mask, 3)  # beyond the 3px strand edge band
        assert (p.rgba[interior][:, 3] == 255).all()
    hard = decompose(rgba, seeds=SEEDS, edge_refine=False)
    for p in hard:
        assert (p.rgba[p.mask] == rgba[p.mask]).all()


def test_pack_and_psd_roundtrip(rgba, tmp_path):
    parts = decompose(rgba, seeds=SEEDS)
    man = write_pack(parts, rgba, tmp_path)
    assert (tmp_path / "character.psd").stat().st_size > 1000
    info = read_psd_layers(tmp_path / "character.psd")
    assert info["width"] == 480 and info["height"] == 640
    assert info["layers"] == [p["name"] for p in man["parts"]]
    assert (tmp_path / "contact_sheet.png").exists()
    assert len(list((tmp_path / "parts").glob("*.png"))) == len(parts)
    for p in man["parts"]:
        assert p["completed_pct"] >= 0 and len(p["bbox"]) == 4


def test_psd_merged_preview_matches_source(rgba, tmp_path):
    # alpha-blend recomposite back-to-front ~= original where visible;
    # soft AA edges blend neighbouring part colours, so a small mean
    # error at boundaries is expected -- holes or halos are not
    parts = decompose(rgba, seeds=SEEDS)
    canvas = np.zeros(rgba.shape[:2] + (3,), float)
    cover = np.zeros(rgba.shape[:2], float)
    for p in parts:
        a = p.rgba[..., 3:4].astype(float) / 255
        canvas = p.rgba[..., :3] * a + canvas * (1 - a)
        cover = a[..., 0] + cover * (1 - a[..., 0])
    visible = rgba[..., 3] > 16
    err = np.abs(canvas[visible] - rgba[visible][:, :3]).max(1)
    assert err.mean() < 0.5
    assert (err > 16).mean() < 0.01
    assert cover[visible].min() > 0.7        # no pinholes opened


def test_watershed_partitions_every_pixel():
    # painterly gradient scene, opaque: background + character seeds
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = (xx * 255 // w)          # smooth sky gradient
    img[..., 1] = 120 + yy // 2
    img[..., 2] = 200 - yy // 2
    img[..., 3] = 255
    img[30:100, 60:110, :3] = (25, 25, 45)  # dark character block
    img[45:70, 75:95, :3] = (245, 215, 195)  # face
    seeds = [{"name": "background", "points": [[5, 5], [155, 5], [5, 115]]},
             {"name": "hair", "points": [[70, 40], [100, 90]]},
             {"name": "face", "points": [[85, 57]]}]
    from layerlift import watershed_segment
    parts = watershed_segment(img, seeds)
    assert [p.name for p in parts] == ["background", "hair", "face"]
    covered = sum(p.original_px for p in parts)
    assert covered == h * w                      # no rest fragment
    face = parts[2]
    assert face.mask[57, 85] and not face.mask[5, 5]
    # drop background -> transparent cutout parts only
    cut = decompose(img, seeds=seeds, seed_mode="watershed",
                    drop=["background"], bleed=6)
    assert [p.name for p in cut] == ["hair", "face"]
    assert cut[1].completed_px >= 0


def test_auto_covers_all_and_resists_fragmentation():
    # gradient-shaded character: clustering alone shatters this
    h, w = 200, 160
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 4), np.uint8)
    body = (xx > 30) & (xx < 130) & (yy > 20) & (yy < 190)
    img[body, 0] = (40 + xx[body]) % 256
    img[body, 1] = (60 + yy[body] // 2) % 256
    img[body, 2] = 150
    rng = np.random.default_rng(3)
    noise = rng.integers(-14, 15, (h, w, 1))
    img[..., :3] = np.clip(img[..., :3].astype(int) + noise, 0, 255)
    img[body, 3] = 255
    parts = auto_segment(img, max_parts=10, colors=14)
    assert len(parts) <= 10
    covered = sum(p.original_px for p in parts)
    assert covered == int(body.sum())            # nothing dropped
    assert min(p.original_px for p in parts) > 200  # no confetti parts


def test_completion_colours_stay_bounded(rgba):
    # regression: bool neighbour-count made diffusion sum instead of
    # average, blowing completed pixels to white/cyan on real art
    parts = decompose(rgba, seeds=SEEDS, bleed=18)
    face = next(p for p in parts if p.name == "face")
    done = face.rgba[face.completed_mask][:, :3].astype(int)
    src = rgba[face.mask][:, :3].astype(int)
    assert done.max() <= src.max() + 2
    assert abs(done.mean() - src.mean()) < 40


def test_watershed_strokes_radius_and_edge_snap():
    # dark thin chain over pale sky + dark eyes on pale face:
    # strokes + radius keep the chain thin, squared-edge cost keeps
    # eyes off the face (regression from real painterly art)
    h, w = 140, 180
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (150, 180, 210); img[..., 3] = 255       # sky
    img[40:110, 50:130, :3] = (20, 25, 35)                  # hair mass
    img[60:105, 70:115, :3] = (90, 130, 165)                # face
    img[70:80, 78:92, :3] = (5, 15, 25)                     # eye L
    img[70:80, 98:110, :3] = (5, 15, 25)                    # eye R
    for i in range(120):                                    # chain diagonal
        img[i, 150 - i // 3, :3] = (10, 20, 30)
        img[i, 151 - i // 3, :3] = (10, 20, 30)
    seeds = [{"name": "background", "points": [[5, 5], [175, 130], [160, 60]]},
             {"name": "hair", "points": [[60, 50], [120, 50]]},
             {"name": "face", "points": [[92, 95], [92, 65]]},
             {"name": "eyes", "points": [[85, 75], [104, 75]], "radius": 25,
              "strokes": [[[78, 72], [92, 72]], [[98, 72], [110, 72]]]},
             {"name": "chain", "points": [[150, 5]], "radius": 8,
              "strokes": [[[150, 0], [112, 119]]]}]
    from layerlift import watershed_segment
    parts = {p.name: p for p in watershed_segment(img, seeds)}
    assert parts["eyes"].mask[75, 85] and parts["eyes"].mask[75, 104]
    assert not parts["eyes"].mask[95, 92]                   # not face band
    assert parts["face"].mask[95, 92]
    assert parts["chain"].mask[60, 131]
    assert parts["chain"].original_px < 4000                # no sky wedge
    assert sum(p.original_px for p in parts.values()) == h * w


def test_guided_filter_snaps_to_guide_edge():
    # mask edge offset from the painted edge: guided alpha must follow
    # the guide (dark hair | pale face), not just blur the mask
    from layerlift import guided_filter
    guide = np.zeros((40, 80), np.float32)
    guide[:, 40:] = 0.9                      # painted edge at x=40
    mask = np.zeros((40, 80), np.float32)
    mask[:, :40] = 1.0                       # mask edge on painted edge
    q = guided_filter(guide, mask, radius=2, eps=0.002)
    assert q[20, 30] > 0.95                  # inside stays solid
    assert q[20, 60] < 0.05                  # outside stays empty
    # transition hugs the guide edge: sharper than a plain box blur
    from layerlift.core import _box_filter
    blur = _box_filter(mask, 2)
    assert q[20, 38] > blur[20, 38] and q[20, 41] < blur[20, 41]
    row = q[20, 35:48]
    assert (np.diff(row) <= 0.05).all()      # monotone transition


def test_edge_refinement_softens_and_decontaminates():
    # dark hair over pale face: soft intermediate alpha appears, fringe
    # colour is hair-dark (own colour), never face-pale halo; the
    # back-most part never loses alpha
    h, w = 100, 140
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (240, 210, 190); img[..., 3] = 255       # face
    yy, xx = np.mgrid[0:h, 0:w]
    hair = yy < 45 + (xx % 7)                               # jagged fringe
    img[hair, :3] = (25, 30, 45)
    seeds = [{"name": "face", "points": [[70, 85]]},
             {"name": "hair_front", "points": [[70, 15]]}]
    parts = decompose(img, seeds=seeds, seed_mode="watershed", bleed=8)
    hair_p = next(p for p in parts if p.name == "hair_front")
    inter = (hair_p.rgba[..., 3] > 8) & (hair_p.rgba[..., 3] < 247)
    assert inter.sum() > 50                                  # AA exists
    assert hair_p.edge_mask is not None and hair_p.edge_mask.sum() > 20
    fringe_rgb = hair_p.rgba[hair_p.edge_mask][:, :3].astype(int)
    assert fringe_rgb.mean() < 90                            # dark, no halo
    face_p = next(p for p in parts if p.name == "face")
    assert (face_p.rgba[face_p.mask][:, 3] == 255).all()     # back part solid
    from layerlift import manifest
    man = manifest(parts, (w, h))
    assert all("edge_px" in p for p in man["parts"])


def test_live2d19_seed_template():
    from layerlift import LIVE2D19_PARTS, seed_template
    seeds = seed_template(1000, 1200, face_box=[350, 150, 650, 450])
    assert [s["name"] for s in seeds] == list(LIVE2D19_PARTS)
    by = {s["name"]: s for s in seeds}
    # character's own left/right: eye_r is screen-left of eye_l
    assert by["eye_r"]["points"][0][0] < by["eye_l"]["points"][0][0]
    # brow sits just above the eye; nose/mouth are face-baked (no seeds)
    assert by["brow_r"]["points"][0][1] < by["eye_r"]["points"][0][1]
    assert not {"nose", "mouth_upper", "mouth_lower"} & set(by)
    assert by["eye_r"]["radius"] > 0 and by["eye_r"]["strokes"]
    # transparent cutout: no background/accessory seeds on transparency
    cut = seed_template(1000, 1200, include_background=False)
    assert len(cut) == 14
    assert "background" not in {s["name"] for s in cut}


def test_refine_to_live2d19_splits_coarse(rgba):
    parts = decompose(rgba, seeds=SEEDS, live2d19=True)
    names = [p.name for p in parts]
    # demo eyes are flat solid colour: honest iris-only, no fake white
    for want in ("eye_r_iris", "eye_l_iris", "brow_r", "brow_l",
                 "hair_side_r", "hair_side_l",
                 "hair_front_01", "hair_front_02", "hair_front_03", "collar"):
        assert want in names, want
    assert "eyes" not in names and "hair_front" not in names
    # nose stays baked; the demo's painted red mouth line is
    # confidently detected and splits into upper/lower lip lines
    assert "nose" not in names
    assert {"mouth_upper", "mouth_lower"} <= set(names)
    assert "accessory" not in names  # the mouth was the rest slot
    # screen-left eye is character-right, and it sits left of eye_l
    eye_r = next(p for p in parts if p.name == "eye_r_iris")
    eye_l = next(p for p in parts if p.name == "eye_l_iris")
    assert eye_r.pivot()[0] < eye_l.pivot()[0]
    # no original pixel lost or double-claimed by refinement
    total = sum(p.original_px for p in parts)
    assert total == int((rgba[..., 3] > 16).sum())
    # back-to-front standard order
    from layerlift import LIVE2D19_PARTS
    idx = [LIVE2D19_PARTS.index(n) for n in names if n in LIVE2D19_PARTS]
    assert idx == sorted(idx)
    assert "eye_r" not in names  # slot present as sub-layers, not missing


def test_parameters_and_physics_config(rgba, tmp_path):
    import json as _json
    parts = decompose(rgba, seeds=SEEDS, live2d19=True)
    man = write_pack(parts, rgba, tmp_path)
    params = _json.loads((tmp_path / "parameters.json").read_text())
    ids = [p["id"] for p in params["parameters"]]
    # 19 base + mouth OpenY/Form, emitted only because a mouth
    # layer was actually split on the demo art
    assert len(ids) == 21 and "ParamAngleX" in ids and "ParamHairFront" in ids
    assert "ParamMouthOpenY" in ids and "ParamMouthForm" in ids
    rig = params["rig_plan"]
    # tutorial route: manual outline mesh, 2 eye keyforms,
    # 3 mouth keyforms, moderate deform paths, light vertex budget
    assert rig["eyes"]["eye_r"]["keyform_values"] == [0, 1]
    assert rig["eyes"]["eye_l"]["keyform_values"] == [0, 1]
    assert rig["mouth"]["status"] == "split"
    assert rig["mouth"]["keyform_values"]["ParamMouthOpenY"] == [0, 0.5, 1]
    anchors = rig["mouth"]["deform_path_anchors"]
    assert anchors["left_corner"][0] < anchors["centre"][0] \
        < anchors["right_corner"][0]
    for eye in rig["eyes"].values():
        assert eye["deform_path"]["hardness"] == 50
        assert eye["deform_path"]["width_px"] <= 200
    assert all(m["mode"] == "manual_outline"
               for m in rig["mesh"].values())
    assert rig["mesh_vertex_estimate_total"] == sum(
        m["vertex_estimate"] for m in rig["mesh"].values())
    assert rig["mesh_vertex_estimate_total"] < 400  # low-end friendly
    assert params["part_bindings"]["mouth_upper"][0] == "ParamMouthOpenY"
    assert params["part_bindings"]["eye_r_iris"][0] == "ParamEyeROpen"
    assert params["part_bindings"]["eye_l_iris"][0] == "ParamEyeLOpen"
    assert params["blink_plan"]["eye_blink_group"] == \
        ["ParamEyeLOpen", "ParamEyeROpen"]
    assert "moc3" in params["note"]          # honesty: no rig claimed
    phys = _json.loads((tmp_path / "character.physics3.json").read_text())
    meta = phys["Meta"]
    assert meta["PhysicsSettingCount"] == len(phys["PhysicsSettings"]) >= 3
    assert meta["TotalInputCount"] == sum(len(s["Input"]) for s in phys["PhysicsSettings"])
    assert meta["VertexCount"] == sum(len(s["Vertices"]) for s in phys["PhysicsSettings"])
    groups = {s["Id"]: s for s in phys["PhysicsSettings"]}
    # back hair longer/heavier than front, never identical settings
    assert (groups["PhysicsHairBack"]["Vertices"][1]["Position"]["Y"]
            > groups["PhysicsHairFront"]["Vertices"][1]["Position"]["Y"])
    assert "missing_standard_parts" in man
    assert "background" in man["missing_standard_parts"]  # transparent demo


def test_cli_preset_live2d19(tmp_path):
    from layerlift.cli import main
    from PIL import Image as _Image
    # opaque painterly-ish scene: sky, hair mass, face, eyes
    img = np.zeros((300, 300, 4), np.uint8)
    img[..., :3] = (140, 175, 215); img[..., 3] = 255
    img[40:220, 80:220, :3] = (30, 35, 55)       # hair
    img[90:190, 105:195, :3] = (245, 218, 198)   # face
    img[120:135, 120:140, :3] = (20, 40, 90)     # eye screen-left
    img[120:135, 160:180, :3] = (20, 40, 90)     # eye screen-right
    img[220:300, 70:230, :3] = (90, 110, 160)    # body/skirt
    src = tmp_path / "scene.png"
    _Image.fromarray(img).save(src)
    tpl = tmp_path / "seeds.json"
    assert main([str(src), "--template-out", str(tpl),
                 "--face-box", "105,90,195,190"]) == 0
    import json as _json
    assert len(_json.loads(tpl.read_text())) == 16
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "--preset", "live2d19",
                 "--face-box", "105,90,195,190"]) == 0
    man = _json.loads((out / "manifest.json").read_text())
    assert len(man["parts"]) >= 16  # eye slots may split into sub-layers
    assert man["missing_standard_parts"] == []
    assert (out / "parameters.json").exists()
    assert (out / "character.physics3.json").exists()


def test_watershed_radius_pocket_still_covered():
    # a radius-restricted ring part encloses a pocket it may not enter;
    # every opaque pixel must still land in exactly one part
    img = np.zeros((80, 80, 4), np.uint8)
    img[..., :3] = (160, 190, 220); img[..., 3] = 255
    img[25:55, 25:55, :3] = (30, 30, 40)
    seeds = [{"name": "background", "points": [[2, 2], [77, 77]]},
             {"name": "ring", "points": [[40, 28]], "radius": 6,
              "strokes": [[[28, 28], [52, 28], [52, 52], [28, 52], [28, 28]]]}]
    from layerlift import watershed_segment
    parts = watershed_segment(img, seeds)
    assert sum(p.original_px for p in parts) == 80 * 80


def test_watershed_radius_no_diamond_on_flat_skin():
    # regression (1259px swing art): a radius part on flat skin used
    # to fill its whole Manhattan-diamond allowance by seed proximity
    # (nose/accessory were literal diamonds, side hair arrowheads).
    # Euclidean disc + soft radial cost: patch hugs the seed, corners
    # of the allowance square stay with the surrounding part.
    img = np.zeros((120, 120, 4), np.uint8)
    img[..., :3] = (90, 130, 165); img[..., 3] = 255        # flat skin
    seeds = [{"name": "face", "points": [[10, 10], [110, 10], [10, 110], [110, 110]]},
             {"name": "nose", "points": [[60, 60]], "radius": 24}]
    from layerlift import watershed_segment
    parts = {p.name: p for p in watershed_segment(img, seeds)}
    nose = parts["nose"]
    assert nose.mask[60, 60]
    assert not nose.mask[60 - 23, 60 - 23]                  # square corner
    assert not nose.mask[60, 60 - 23]                       # disc rim
    assert nose.original_px < 0.55 * np.pi * 24 ** 2        # not disc-full
    assert sum(p.original_px for p in parts.values()) == 120 * 120


def test_watershed_stroke_sky_pixels_do_not_seed_flood():
    # chain stroke crossing sky between links: off-colour stroke
    # pixels start with a colour penalty, so the chain part stays on
    # the dark links instead of claiming a pale band along the stroke
    img = np.zeros((160, 160, 4), np.uint8)
    img[..., :3] = (150, 180, 210); img[..., 3] = 255       # sky
    for y in range(0, 160, 16):                             # chain links
        img[y:y + 8, 78:84, :3] = (10, 20, 30)
    seeds = [{"name": "background",
              "points": [[5, 5], [155, 5], [5, 155], [155, 155]]},
             {"name": "chain", "points": [[80, 4]], "radius": 26,
              "strokes": [[[80, 0], [80, 159]]]}]
    from layerlift import watershed_segment
    parts = {p.name: p for p in watershed_segment(img, seeds)}
    chain = parts["chain"]
    lum = img[..., :3].astype(float).mean(2)
    assert chain.mask[4, 80]                                # on a link
    assert (lum[chain.mask] > 110).mean() < 0.35           # mostly dark
    assert sum(p.original_px for p in parts.values()) == 160 * 160


def test_watershed_offset_stroke_snaps_onto_chain():
    # regression (swing art): the template accessory stroke runs
    # ~37px beside the lower chain, on sky; those off-colour seed
    # pixels were stolen by the background flood and the lower
    # chain was never claimed (accessory ended at y337 of ~640).
    # Off-colour stroke points now snap onto the nearby structure.
    img = np.zeros((200, 200, 4), np.uint8)
    img[..., :3] = (150, 180, 210); img[..., 3] = 255       # sky
    for y in range(0, 200, 16):                             # chain links
        img[y:y + 9, 58:64, :3] = (10, 20, 30)
    seeds = [{"name": "background",
              "points": [[5, 5], [195, 5], [5, 195], [195, 195]]},
             {"name": "chain", "points": [[60, 4]], "radius": 44,
              # stroke offset 30px east of the chain, on sky
              "strokes": [[[90, 0], [90, 199]]]}]
    from layerlift import watershed_segment
    parts = {p.name: p for p in watershed_segment(img, seeds)}
    chain = parts["chain"]
    assert chain.mask[180, 60]                              # lower link
    assert chain.mask[196, 60]
    lum = img[..., :3].astype(float).mean(2)
    dark = lum < 60
    assert (chain.mask & dark).sum() > 0.8 * dark.sum()    # links claimed
    assert not chain.mask[:, 85:96].any()                  # no sky band
    assert (lum[chain.mask] > 110).mean() < 0.40           # mostly dark
    assert sum(p.original_px for p in parts.values()) == 200 * 200


def test_accessory_template_traces_full_chain():
    # accessory seed is a long stroke, not one point: a single seed
    # only claimed the top segment of a swing chain on real art
    from layerlift import seed_template
    seeds = seed_template(1259, 1259, face_box=[630, 390, 890, 650])
    acc = next(s for s in seeds if s["name"] == "accessory")
    ys = [pt[1] for stroke in acc["strokes"] for pt in stroke]
    assert max(ys) - min(ys) > 0.4 * 1259
    assert acc["radius"] >= 40


def test_face_cleaning_trims_patches_and_strands():
    # brow blob (bangs block + painted brow line) -> thin arc band,
    # dark exterior returns to front hair, skin to face; strand baked
    # into face moves to front hair; no pixel lost
    from layerlift.core import Part
    from layerlift.live2d import _clean_face_features
    h = w = 200
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (200, 170, 150); img[..., 3] = 255
    img[72:82, 70:131, :3] = (30, 30, 45)        # bangs block
    img[84:88, 72:129, :3] = (60, 40, 40)        # brow line
    img[100:160, 99:101, :3] = (25, 25, 35)      # strand over face
    def mk(name, mask):
        return Part(name, mask, np.zeros((h, w, 4), np.uint8),
                    np.zeros((h, w), bool))
    face_m = np.zeros((h, w), bool); face_m[40:180, 50:150] = True
    brow_m = np.zeros((h, w), bool); brow_m[68:94, 60:140] = True
    face_m &= ~brow_m
    hair_m = np.zeros((h, w), bool); hair_m[0:40, 50:150] = True
    by = {"face": mk("face", face_m), "brow_r": mk("brow_r", brow_m),
          "hair_front_01": mk("hair_front_01", hair_m),
          "hair_front_02": mk("hair_front_02", np.zeros((h, w), bool))}
    total0 = sum(p.mask.sum() for p in by.values())
    _clean_face_features(by, img)
    brow = by["brow_r"].mask
    assert brow.sum() < brow_m.sum() * 0.45       # blob -> arc band
    ys, xs = np.nonzero(brow)
    assert ys.max() - ys.min() < 18               # thin, not a block
    assert brow[85, 100]                          # brow line kept
    assert by["hair_front_01"].mask[75, 100]      # bangs back to hair
    assert by["face"].mask[92, 100]               # skin back to face
    assert not by["face"].mask[130, 100]          # strand moved out
    assert by["hair_front_02"].mask[130, 100]
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_accessory_terminal_shoulder_and_strand_return():
    # long thin chain whose bottom rows widen into a shoulder wedge
    # plus a separated hair strand: wedge -> body, strand -> hair,
    # chain keeps its typical width, no pixel lost
    from layerlift.core import Part
    from layerlift.live2d import _clean_face_features
    h, w = 320, 240
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (170, 190, 215); img[..., 3] = 255      # sky
    img[260:320, 20:120, :3] = (35, 40, 60)                # body
    img[240:320, 60:150, :3] = (30, 40, 55)                # shoulder
    img[:, 150:174, :3] = (30, 45, 60)                     # chain 24px
    img[250:300, 132:136, :3] = (25, 30, 45)               # strand
    img[40:90, 20:70, :3] = (190, 160, 140)                # face skin
    def mk(name, mask):
        return Part(name, mask, np.zeros((h, w, 4), np.uint8),
                    np.zeros((h, w), bool))
    acc_m = np.zeros((h, w), bool)
    acc_m[:, 150:174] = True                               # chain
    acc_m[260:320, 125:174] = True                         # + wedge
    acc_m[250:300, 132:136] = True                         # + strand
    body_m = np.zeros((h, w), bool); body_m[260:320, 20:125] = True
    face_m = np.zeros((h, w), bool); face_m[40:90, 20:70] = True
    bg_m = np.ones((h, w), bool)
    bg_m &= ~acc_m & ~body_m & ~face_m
    hair_m = np.zeros((h, w), bool)
    by = {"face": mk("face", face_m), "accessory": mk("accessory", acc_m),
          "background": mk("background", bg_m), "body": mk("body", body_m),
          "hair_front_03": mk("hair_front_03", hair_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _clean_face_features(by, img)
    acc = by["accessory"].mask
    assert acc[100, 160] and acc[300, 160]        # chain kept whole
    assert not acc[300, 130]                      # wedge gone
    assert by["body"].mask[300, 130]              # wedge -> body
    assert not acc[270, 133]                      # strand gone
    assert by["hair_front_03"].mask[255, 133]     # strand -> hair
    row = np.nonzero(acc[300])[0]
    assert row.max() - row.min() + 1 <= 30        # typical width kept
    assert sum(p.mask.sum() for p in by.values()) == total0

def test_color_guided_filter_keeps_thin_strand():
    # 2px dark strand over skin: colour guide at radius 1 keeps an
    # alpha ridge on the strand instead of washing it out
    from layerlift import guided_filter_color
    guide = np.tile(np.array([0.85, 0.70, 0.60], np.float32), (60, 60, 1))
    guide[:, 29:31] = (0.08, 0.09, 0.14)
    mask = np.zeros((60, 60), np.float32); mask[:, 29:31] = 1.0
    q = guided_filter_color(guide, mask, radius=1, eps=0.0004)
    assert q[30, 29] > 0.75 and q[30, 30] > 0.75    # strand survives
    assert q[30, 20] < 0.05 and q[30, 40] < 0.05     # skin stays empty


def test_completion_disc_and_depoisoned_colour():
    # Euclidean grow disc (no Manhattan diamond corners) and diffusion
    # sources far from the part median (dark strand on the face rim)
    # must not dye the invented area near-black
    from layerlift.core import Part, complete_part
    h = w = 160
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (190, 160, 140); img[..., 3] = 255      # skin
    img[78:83, 60:100, :3] = (15, 15, 25)                  # dark rim strip
    mask = np.zeros((h, w), bool); mask[60:100, 60:100] = True
    front = np.ones((h, w), bool); front[60:100, 60:100] = False
    part = Part("face", mask, np.zeros((h, w, 4), np.uint8),
                np.zeros((h, w), bool))
    complete_part(img, part, [front], bleed=20)
    done = part.completed_mask
    assert done[80, 45]                                    # axis reach
    assert not done[45, 45]                                # diamond corner
    lum = part.rgba[..., :3].astype(float).mean(2)
    assert lum[done].mean() > 110                          # skin-toned fill
    assert (part.rgba[mask] == img[mask]).all()            # originals exact


def test_completion_fills_under_thin_strand_across_part():
    # a 3px hair strand lying across the face: the anti-comb-teeth
    # opening used to delete the grow strip under it, leaving an
    # enclosed transparent slit in the face layer (swing art:
    # 1510px of strand-shaped holes).  Mask on both sides of the
    # strip = bridging, and bridging pixels must complete.
    from layerlift.core import Part, complete_part
    h = w = 160
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (190, 160, 140); img[..., 3] = 255      # skin
    img[40:120, 78:81, :3] = (15, 15, 25)                  # strand
    mask = np.zeros((h, w), bool); mask[40:120, 40:120] = True
    mask[:, 78:81] = False                                 # strand owns it
    front = np.zeros((h, w), bool); front[:, 78:81] = True
    part = Part("face", mask, np.zeros((h, w, 4), np.uint8),
                np.zeros((h, w), bool))
    complete_part(img, part, [front], bleed=14)
    assert part.completed_mask[45:115, 78:81].all()        # no slit
    lum = part.rgba[..., :3].astype(float).mean(2)
    assert lum[80, 79] > 110                               # skin-toned
    # a thin front spike beyond the silhouette still does not grow
    # comb-teeth: mask on one side only, opening removes it
    front2 = np.zeros((h, w), bool); front2[40:120, 120:123] = True
    part2 = Part("face", mask.copy(), np.zeros((h, w, 4), np.uint8),
                 np.zeros((h, w), bool))
    complete_part(img, part2, [front2], bleed=14)
    assert not part2.completed_mask[:, 121:123].any()


def test_completion_reflection_continues_gradient_and_texture():
    # 补图: bangs lifted off a forehead -- the invented skin must
    # continue the painted gradient (darker upward here) and the
    # strand-stripe texture, not flatten into a grey diffusion
    # smear.  Ground truth under the occluder is known by formula.
    from layerlift.core import Part, complete_part
    h = w = 200
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.zeros((h, w, 3), float)
    t[..., 0] = 150 + yy / 3
    t[..., 1] = 120 + yy / 4
    t[..., 2] = 110
    t[..., 0] += ((xx // 6) % 2) * 36 - 18      # strand stripes
    truth = np.zeros((h, w, 4), np.uint8)
    truth[..., :3] = np.clip(t, 0, 255)
    truth[..., 3] = 255
    img = truth.copy()
    img[:70, :, :3] = (20, 20, 35)               # bangs occluder
    mask = np.zeros((h, w), bool); mask[70:, :] = True
    front = np.zeros((h, w), bool); front[:70, :] = True
    part = Part("face", mask, np.zeros((h, w, 4), np.uint8),
                np.zeros((h, w), bool))
    complete_part(img, part, [front], bleed=40)
    done = part.completed_mask
    assert done[35, 50:150].all()
    err = np.abs(part.rgba[done][:, :3].astype(int)
                 - truth[done][:, :3].astype(int)).mean()
    assert err < 8                               # measured ~3.1
    lum = part.rgba[..., 0].astype(float)
    # gradient direction survives: invented row 35 is darker than
    # the boundary row 65, as painted (diffusion flattened this)
    assert lum[35, 50:150].mean() < lum[65, 50:150].mean() - 5
    # texture survives: stripe contrast in the invented area
    assert part.rgba[done][:, 0].std() > 0.55 * truth[done][:, 0].std()
    assert (part.rgba[mask] == img[mask]).all()  # originals exact


def test_background_completes_as_full_plate():
    # character lifted off a scene: the background layer must be a
    # full plate under the whole silhouette, not a bleed rim around
    # a character-shaped transparent hole
    img = np.zeros((120, 160, 4), np.uint8)
    img[..., 0] = 100; img[..., 1] = 150; img[..., 2] = 210
    img[..., 3] = 255
    img[30:100, 60:110, :3] = (25, 25, 45)       # hair/body block
    img[45:70, 75:95, :3] = (245, 215, 195)      # face
    seeds = [{"name": "background", "points": [[5, 5], [155, 5], [5, 115]]},
             {"name": "hair", "points": [[70, 40], [100, 90]]},
             {"name": "face", "points": [[85, 57]]}]
    parts = decompose(img, seeds=seeds, seed_mode="watershed", bleed=6)
    bg = parts[0]
    assert (bg.rgba[30:100, 60:110, 3] == 255).all()   # no hole
    centre = bg.rgba[65, 85, :3].astype(int)           # under face
    assert np.abs(centre - [100, 150, 210]).max() < 25  # sky, invented
    assert bg.completed_px > 3000


def test_accessory_sky_band_returns_to_background():
    # pale sky strip beside a dark chain returns to background;
    # pale highlights hugging the chain core stay
    from layerlift.core import Part
    from layerlift.live2d import _clean_face_features
    h = w = 200
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (170, 190, 215); img[..., 3] = 255      # sky
    img[:, 95:106, :3] = (30, 45, 60)                      # chain
    img[::20, 99:101, :3] = (200, 215, 230)                # link highlights
    img[150:190, 20:70, :3] = (190, 160, 140)              # face skin
    def mk(name, mask):
        return Part(name, mask, np.zeros((h, w, 4), np.uint8),
                    np.zeros((h, w), bool))
    acc_m = np.zeros((h, w), bool); acc_m[:, 89:109] = True  # chain + sky band
    bg_m = np.ones((h, w), bool); bg_m[:, 89:109] = False
    face_m = np.zeros((h, w), bool); face_m[150:190, 20:70] = True
    bg_m &= ~face_m
    by = {"face": mk("face", face_m), "accessory": mk("accessory", acc_m),
          "background": mk("background", bg_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _clean_face_features(by, img)
    assert not by["accessory"].mask[100, 90]               # sky band gone
    assert by["background"].mask[100, 90]
    assert by["accessory"].mask[100, 100]                  # chain kept
    assert by["accessory"].mask[100, 99]                   # highlight kept
    assert sum(p.mask.sum() for p in by.values()) == total0


def _painted_eye_scene():
    # face with two painted eyes: white, blue iris, dark upper lash
    img = np.zeros((300, 300, 4), np.uint8)
    img[..., :3] = (245, 218, 198); img[..., 3] = 255
    img[:60, :, :3] = (40, 35, 60)                      # hair band
    for cx in (110, 190):
        img[118:152, cx - 28:cx + 28, :3] = (250, 250, 252)   # white
        img[120:150, cx - 13:cx + 13, :3] = (35, 80, 200)     # iris
        img[128:142, cx - 6:cx + 6, :3] = (10, 10, 25)        # pupil
        img[112:120, cx - 30:cx + 30, :3] = (15, 12, 20)      # upper lash
        img[152:156, cx - 24:cx + 24, :3] = (60, 45, 50)      # lower lash
    return img


def test_eye_detail_split_and_blink():
    from layerlift import render_blink
    from layerlift.live2d import seed_template
    img = _painted_eye_scene()
    seeds = seed_template(300, 300, [70, 60, 230, 240],
                          include_background=False)
    parts = decompose(img, seeds=seeds, seed_mode="watershed",
                      live2d19=True)
    names = [p.name for p in parts]
    for eye in ("eye_r", "eye_l"):
        for suffix in ("white", "iris", "lash_upper", "lash_lower"):
            assert f"{eye}_{suffix}" in names, names
        # back-to-front inside the slot: white < iris < lashes
        idx = [names.index(f"{eye}_{s}") for s in
               ("white", "iris", "lash_upper", "lash_lower")]
        assert idx == sorted(idx)
    by = {p.name: p for p in parts}
    # white really is the bright part, lash the dark line
    assert img[..., :3][by["eye_r_white"].mask].mean() > 200
    assert img[..., :3][by["eye_r_lash_upper"].mask].mean() < 80
    # no original pixel lost or double-claimed by the eye split
    assert sum(p.original_px for p in parts) == int((img[..., 3] > 16).sum())
    # blink: closed frame differs, iris area collapses, lash travels
    open_f = render_blink(parts, 1.0).astype(int)
    half_f = render_blink(parts, 0.5).astype(int)
    shut_f = render_blink(parts, 0.0).astype(int)
    eye_box = (slice(105, 165), slice(70, 150))
    d_half = np.abs(open_f[eye_box] - half_f[eye_box]).mean()
    d_shut = np.abs(open_f[eye_box] - shut_f[eye_box]).mean()
    assert d_shut > d_half > 1.0
    # iris blue largely gone when shut (squashed under the lash line)
    def blue(frame):
        crop = frame[eye_box][..., :3]
        return int(((crop[..., 2] > 150) & (crop[..., 0] < 90)).sum())
    assert blue(shut_f) < 0.35 * blue(open_f)
    # openness clamps
    assert np.array_equal(render_blink(parts, 2.0), render_blink(parts, 1.0))


def test_sway_puppet_pin_loop():
    # AE puppet-pin sway: root pin fixed, tip swings, strands lag,
    # pingpong+ease loop is seamless and hole-free
    from layerlift import render_sway, sway_plan
    from layerlift.core import Part

    def mk(name, mask, color):
        rgba = np.zeros(mask.shape + (4,), np.uint8)
        rgba[mask] = color
        return Part(name, mask, rgba, np.zeros_like(mask))

    h = w = 400
    bg = np.ones((h, w), bool)
    bg[280:360, 90:170] = False   # backdrop not completed under hair tip
    hair_r = np.zeros((h, w), bool); hair_r[40:340, 110:145] = True
    hair_l = np.zeros((h, w), bool); hair_l[40:340, 255:290] = True
    skirt = np.zeros((h, w), bool); skirt[300:395, 150:250] = True
    parts = [mk("background", bg, (200, 220, 255, 255)),
             mk("skirt", skirt, (240, 120, 160, 255)),
             mk("hair_side_r", hair_r, (30, 30, 80, 255)),
             mk("hair_side_l", hair_l, (30, 30, 80, 255))]

    def dark_cx(frame, y0, y1, x0, x1):
        crop = frame[y0:y1, x0:x1]
        dark = crop[..., :3].mean(2) < 80
        ys, xs = np.nonzero(dark)
        return xs.mean() + x0

    frames = [render_sway(parts, i / 48) for i in range(48)]
    # seamless loop: phase 1 is phase 0, wrap step is an ordinary step
    assert np.array_equal(render_sway(parts, 0.0), render_sway(parts, 1.0))
    diffs = [np.abs(frames[i].astype(int)
                    - frames[(i + 1) % 48].astype(int)).mean()
             for i in range(48)]
    assert max(diffs) < 2.5 * float(np.mean(diffs))   # no jump/pop
    # no holes opened over the opaque background at any phase
    assert all(f[..., 3].min() == 255 for f in frames[::6])
    # root pin fixed, tip pin swings several px
    root = [dark_cx(f, 42, 70, 80, 180) for f in frames[::4]]
    tip = [dark_cx(f, 300, 335, 80, 180) for f in frames[::4]]
    assert max(root) - min(root) < 1.0
    assert max(tip) - min(tip) > 4.0
    # pingpong ease: tip moves slower near an extreme than mid-swing
    tip_all = np.array([dark_cx(f, 300, 335, 80, 180) for f in frames])
    steps = np.abs(np.diff(np.concatenate([tip_all, tip_all[:1]])))
    assert steps.max() > 2.0 * steps.min()
    # strands lag: left/right tips do not peak in the same frame
    tip_l = np.array([dark_cx(f, 300, 335, 220, 330) for f in frames])
    assert abs(int(np.argmax(tip_all)) - int(np.argmax(tip_l))) >= 1
    # plan: pins + lag ordering front clusters, head rigid, bg static
    plan = sway_plan(parts + [mk("hair_front_01", hair_r, (0, 0, 0, 255)),
                              mk("hair_front_03", hair_l, (0, 0, 0, 255)),
                              mk("face", skirt, (0, 0, 0, 255))])["parts"]
    assert plan["background"]["mode"] == "static"
    assert plan["hair_side_r"]["pins_v"] == [0.0, 0.5, 1.0]
    assert plan["hair_front_03"]["lag_rad"] \
        > plan["hair_front_01"]["lag_rad"]
    assert plan["face"]["mode"] == "head"


def test_overall_idle_sway_and_blink_together():
    # one timeline: hair/skirt/chain sway AND the blink in the
    # same frames; seamless 4s loop, no holes
    from layerlift import blink_openness, render_overall
    from layerlift.core import Part

    def mk(name, mask, color):
        rgba = np.zeros(mask.shape + (4,), np.uint8)
        rgba[mask] = color
        return Part(name, mask, rgba, np.zeros_like(mask))

    h = w = 400
    bg = np.ones((h, w), bool)
    face = np.zeros((h, w), bool); face[60:200, 140:260] = True
    white = np.zeros((h, w), bool); white[110:140, 170:205] = True
    iris = np.zeros((h, w), bool); iris[112:138, 182:196] = True
    lash_u = np.zeros((h, w), bool); lash_u[106:112, 168:208] = True
    lash_l = np.zeros((h, w), bool); lash_l[140:144, 170:205] = True
    hair = np.zeros((h, w), bool); hair[40:340, 110:145] = True
    skirt = np.zeros((h, w), bool); skirt[300:395, 150:250] = True
    chain = np.zeros((h, w), bool); chain[40:320, 300:312] = True
    parts = [mk("background", bg, (200, 220, 255, 255)),
             mk("hair_back", hair, (30, 30, 80, 255)),
             mk("skirt", skirt, (240, 120, 160, 255)),
             mk("face", face, (245, 205, 180, 255)),
             mk("eye_r_white", white, (255, 255, 255, 255)),
             mk("eye_r_iris", iris, (40, 90, 220, 255)),
             mk("eye_r_lash_upper", lash_u, (10, 10, 10, 255)),
             mk("eye_r_lash_lower", lash_l, (10, 10, 10, 255)),
             mk("accessory", chain, (60, 60, 60, 255))]

    # timeline: open at both loop ends, shut inside the blink
    assert blink_openness(0.0) == blink_openness(1.0) == 1.0
    assert blink_openness(0.605) == 0.0
    assert 0.0 < blink_openness(0.65) < 1.0

    frames = [render_overall(parts, i / 96) for i in range(96)]
    # seamless: t=1 is t=0, wrap step is an ordinary step
    assert np.array_equal(render_overall(parts, 0.0),
                          render_overall(parts, 1.0))
    diffs = [np.abs(frames[i].astype(int)
                    - frames[(i + 1) % 96].astype(int)).mean()
             for i in range(96)]
    # wrap step is ordinary; the blink close is legitimately the
    # fastest step (0.16s), but nothing pops
    assert diffs[-1] < 2.0 * float(np.mean(diffs))
    assert max(diffs) < 5.0 * float(np.mean(diffs))
    assert all(f[..., 3].min() == 255 for f in frames[::8])

    def blue(frame):
        crop = frame[100:150, 160:215].astype(int)
        return int(((crop[..., 2] > 180)
                    & (crop[..., 0] < 90)).sum())

    def dark_cx(frame, y0, y1, x0, x1):
        crop = frame[y0:y1, x0:x1]
        ys, xs = np.nonzero(crop[..., :3].mean(2) < 80)
        return xs.mean() + x0

    open_f = frames[0]
    shut_f = frames[58]          # t=0.604, inside the blink hold
    assert blue(open_f) > 200
    assert blue(shut_f) < 0.2 * blue(open_f)   # eye really shut
    # ...while hair tip, skirt hem and chain are all mid-sway:
    # their positions differ across the loop, incl. at the blink
    for y0, y1, x0, x1 in ((300, 335, 80, 180),      # hair tip
                           (280, 318, 270, 340)):    # chain lower end
        cxs = [dark_cx(f, y0, y1, x0, x1) for f in frames[::4]]
        assert max(cxs) - min(cxs) > 2.0, (y0, cxs)

    def pink_cx(frame):   # skirt hem (pink, not dark)
        crop = frame[360:392, 140:260].astype(int)
        ys, xs = np.nonzero((crop[..., 0] > 200)
                            & (crop[..., 1] < 170))
        return xs.mean() + 140

    cxs = [pink_cx(f) for f in frames[::4]]
    assert max(cxs) - min(cxs) > 2.0, cxs


def _mk_part(name, mask):
    from layerlift.core import Part
    return Part(name, mask, np.zeros(mask.shape + (4,), np.uint8),
                np.zeros_like(mask))


def test_face_intrusions_move_to_hair_and_background():
    # dark hair mass + pale sky chunk baked into face move out to the
    # parts they touch; an isolated dark feature stays in the face
    from layerlift.live2d import _clean_face_features
    h = w = 200
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (170, 190, 215); img[..., 3] = 255      # sky
    img[40:160, 40:160, :3] = (190, 160, 140)              # skin
    img[40:160, 40:70, :3] = (20, 20, 35)                  # hair mass
    img[140:160, 120:160, :3] = (205, 225, 240)            # sky chunk
    img[90:100, 95:115, :3] = (30, 25, 30)                 # isolated feature
    face_m = np.zeros((h, w), bool); face_m[40:160, 55:160] = True
    hair_m = np.zeros((h, w), bool); hair_m[40:160, 40:55] = True
    bg_m = np.ones((h, w), bool); bg_m[40:160, 40:160] = False
    by = {"face": _mk_part("face", face_m),
          "hair_front_01": _mk_part("hair_front_01", hair_m),
          "background": _mk_part("background", bg_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _clean_face_features(by, img)
    assert by["hair_front_01"].mask[100, 60]               # hair mass out
    assert not by["face"].mask[100, 60]
    assert by["background"].mask[150, 140]                 # sky chunk out
    assert by["face"].mask[95, 105]                        # feature stays
    assert by["face"].mask[100, 130]                       # skin stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_accessory_envelope_reclaims_stolen_links():
    # chain-coloured link fragments inside the chain's row envelope
    # that landed in hair return to accessory; dark hair beside the
    # chain and a chain-coloured shoulder outside the envelope stay
    from layerlift.live2d import _reclaim_accessory_envelope
    h = w = 200
    lum = np.full((h, w), 190.0, np.float32)               # sky
    lum[:, 95:106] = 70.0                                  # chain
    lum[80:95, 88:95] = 20.0                               # dark hair
    lum[160:200, 130:180] = 70.0                           # far shoulder
    acc_m = np.zeros((h, w), bool); acc_m[:, 95:101] = True
    hair_m = np.zeros((h, w), bool)
    hair_m[80:95, 88:106] = True                           # stole 101:106
    body_m = np.zeros((h, w), bool); body_m[160:200, 130:180] = True
    by = {"accessory": _mk_part("accessory", acc_m),
          "hair_front_03": _mk_part("hair_front_03", hair_m),
          "body": _mk_part("body", body_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _reclaim_accessory_envelope(by, lum)
    assert by["accessory"].mask[87, 103]                   # link reclaimed
    assert by["hair_front_03"].mask[87, 90]                # dark hair stays
    assert by["body"].mask[180, 150]                       # far stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_eye_lash_thickness_capped():
    # lash merges into a dark iris with no gap: upper lash layer
    # must stay a thin band, not a slab over the iris top
    from layerlift.live2d import _split_eye_detail
    img = np.zeros((120, 160, 4), np.uint8)
    img[..., :3] = (200, 180, 170); img[..., 3] = 255      # skin
    mask = np.zeros((120, 160), bool); mask[40:85, 40:120] = True
    img[40:85, 40:120, :3] = (60, 70, 90)                  # shadowed white
    img[45:80, 65:95, :3] = (25, 30, 45)                   # dark iris
    img[40:47, 40:120, :3] = (8, 8, 14)                    # upper lash
    img[80:84, 50:110, :3] = (15, 14, 20)                  # lower lash
    subs = _split_eye_detail(mask, img)
    assert set(subs) == {"white", "iris", "lash_upper", "lash_lower"}
    ys = np.nonzero(subs["lash_upper"])[0]
    assert ys.max() - ys.min() + 1 <= 12                    # thin, not slab
    assert subs["iris"][60, 80]                            # iris centre kept
    total = sum(m.sum() for m in subs.values())
    assert total == mask.sum()                             # exact partition


def test_accessory_components_reclaim_whole_links():
    # a whole detached link in hair (chain luminance, touching the
    # chain) moves whole, including the link it shields; a dark
    # hair blob touching the chain and a chain-coloured blob far
    # from the chain stay put
    from layerlift.live2d import _reclaim_accessory_components
    h, w = 400, 200
    lum = np.full((h, w), 190.0, np.float32)               # sky
    lum[:, 95:101] = 60.0                                  # chain
    lum[60:72, 101:112] = 58.0                             # stolen link
    lum[72:84, 103:114] = 55.0                             # shielded link
    lum[120:140, 80:95] = 15.0                             # dark hair blob
    lum[160:180, 150:170] = 60.0                           # far blob
    acc_m = np.zeros((h, w), bool); acc_m[:, 95:101] = True
    hair_m = np.zeros((h, w), bool)
    hair_m[0:50, 0:60] = True                              # main mass
    lum[0:50, 0:60] = 15.0
    hair_m[60:72, 101:112] = True
    body_m = np.zeros((h, w), bool)
    body_m[150:200, 0:80] = True                           # main mass
    lum[150:200, 0:80] = 12.0
    body_m[72:84, 103:114] = True
    body_m[120:140, 80:95] = True
    body_m[160:180, 150:170] = True
    by = {"accessory": _mk_part("accessory", acc_m),
          "hair_front_03": _mk_part("hair_front_03", hair_m),
          "body": _mk_part("body", body_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _reclaim_accessory_components(by, lum)
    assert by["accessory"].mask[66, 108]                   # whole link
    assert by["accessory"].mask[78, 110]                   # shielded link
    assert by["body"].mask[130, 87]                        # dark blob stays
    assert by["body"].mask[170, 160]                       # far blob stays
    assert by["hair_front_03"].mask[25, 30]                # main mass stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_bright_hair_fragments_return_to_face():
    # detached neck-bright fragment in front hair returns to face;
    # a dark strand fragment and a bright fragment touching sky
    # stay hair
    from layerlift.live2d import _return_bright_hair_fragments
    h = w = 200
    lum = np.full((h, w), 190.0, np.float32)
    face_m = np.zeros((h, w), bool); face_m[60:160, 60:140] = True
    lum[60:160, 60:140] = 150.0                            # skin
    hair_m = np.zeros((h, w), bool)
    hair_m[0:60, 40:160] = True                            # main mass
    lum[0:60, 40:160] = 20.0
    hair_m[160:170, 80:105] = True                         # neck fragment
    lum[160:170, 80:105] = 120.0
    hair_m[100:130, 45:52] = True                          # dark strand
    lum[100:130, 45:52] = 25.0
    face_m[100:130, 52:60] = True
    lum[100:130, 52:60] = 150.0
    hair_m[170:185, 150:175] = True                        # bright, sky-side
    lum[170:185, 150:175] = 120.0
    face_m[160:185, 60:140] = True                         # neck around it
    lum[160:185, 60:140] = 140.0
    face_m[160:170, 80:105] = False
    lum[160:170, 80:105] = 120.0
    bg_m = np.ones((h, w), bool)
    bg_m[face_m | hair_m] = False
    by = {"face": _mk_part("face", face_m),
          "hair_front_02": _mk_part("hair_front_02", hair_m),
          "background": _mk_part("background", bg_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _return_bright_hair_fragments(by, lum, skin_med=150.0)
    assert by["face"].mask[165, 95]                        # neck returned
    assert by["hair_front_02"].mask[115, 48]               # strand stays
    assert by["hair_front_02"].mask[177, 160]              # sky-side stays
    assert by["hair_front_02"].mask[30, 100]               # main stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_eye_white_consolidated_not_specks():
    # scattered bright specks in the eye fold/bridge into a white
    # band with far fewer components; partition stays exact
    from layerlift.live2d import _split_eye_detail
    from layerlift.core import _components
    img = np.zeros((120, 160, 4), np.uint8)
    img[..., :3] = (200, 180, 170); img[..., 3] = 255
    mask = np.zeros((120, 160), bool); mask[40:85, 40:120] = True
    img[40:85, 40:120, :3] = (55, 65, 85)                  # shadowed white
    img[45:80, 65:95, :3] = (25, 30, 45)                   # iris
    img[40:47, 40:120, :3] = (8, 8, 14)                    # upper lash
    img[80:84, 50:110, :3] = (15, 14, 20)                  # lower lash
    for x in range(44, 118, 7):                            # bright specks
        img[58:60, x:x + 2, :3] = (150, 165, 185)
    subs = _split_eye_detail(mask, img)
    white = subs["white"]
    comp = _components(np.zeros(mask.shape, np.int32), white)
    n_comp = len(np.unique(comp[white]))
    assert n_comp <= 6, n_comp
    assert sum(m.sum() for m in subs.values()) == mask.sum()


def test_sky_between_strands_returns_to_background():
    # sky claimed by a dark hair layer (bright, far from the dark
    # core, background-coloured) returns to background; a white
    # ornament enclosed in the hair and a light-hair part stay put
    from layerlift.live2d import _return_sky_in_hair
    h = w = 200
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (100, 140, 175); img[..., 3] = 255     # sky
    hair_m = np.zeros((h, w), bool)
    hair_m[20:180, 80:180] = True                         # dark mass
    img[20:180, 80:180, :3] = (10, 18, 28)
    hair_m[60:140, 30:80] = True                          # sky wedge
    img[60:140, 30:80, :3] = (105, 145, 178)
    hair_m[90:115, 120:150] = True                        # white bow
    img[90:115, 120:150, :3] = (242, 240, 238)
    light_m = np.zeros((h, w), bool)
    light_m[0:18, 0:200] = True                           # blonde strip
    img[0:18, 0:200, :3] = (215, 185, 120)
    bg_m = np.ones((h, w), bool)
    bg_m[hair_m | light_m] = False
    by = {"background": _mk_part("background", bg_m),
          "hair_front_01": _mk_part("hair_front_01", hair_m),
          "hair_front_02": _mk_part("hair_front_02", light_m)}
    lum = img[..., :3].astype(np.float32).mean(2)
    total0 = sum(p.mask.sum() for p in by.values())
    _return_sky_in_hair(by, img, lum)
    assert by["background"].mask[100, 50]                 # sky returned
    assert by["hair_front_01"].mask[100, 135]            # bow stays
    assert by["hair_front_01"].mask[40, 130]             # dark mass stays
    assert by["hair_front_02"].mask[9, 100]              # light hair stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_mouth_split_only_on_confidence():
    # clear painted mouth -> upper/lower; faint mouth and a dark
    # diagonal strand in the mouth zone stay face-baked (no patch);
    # an explicitly seeded mouth is respected and split
    from layerlift import refine_to_live2d19, render_mouth
    from layerlift.core import Part

    def build(mouth_rgb, strand=False, seeded=False):
        h, w = 240, 240
        img = np.zeros((h, w, 4), np.uint8)
        img[..., :3] = (245, 218, 198); img[..., 3] = 255   # skin
        face_m = np.zeros((h, w), bool); face_m[40:200, 60:180] = True
        if strand:                                          # diagonal
            for i in range(60):
                img[150 + i // 2, 90 + i, :3] = (30, 25, 25)
                img[151 + i // 2, 90 + i, :3] = (30, 25, 25)
        else:                                               # mouth arc
            for x in range(100, 141):
                y = 165 + int(6 * (1 - ((x - 120) / 20) ** 2))
                img[y:y + 3, x, :3] = mouth_rgb
        parts = [Part("face", face_m, img.copy(),
                      np.zeros((h, w), bool))]
        if seeded:
            mouth_m = np.zeros((h, w), bool)
            mouth_m[165:172, 100:141] = True
            parts[0].mask &= ~mouth_m
            parts.append(Part("mouth", mouth_m, img.copy(),
                              np.zeros((h, w), bool)))
        out = refine_to_live2d19(parts, rgba=img)
        return {p.name: p for p in out}, out

    by, parts = build((170, 70, 70))
    assert {"mouth_upper", "mouth_lower"} <= set(by)
    assert by["mouth_upper"].mask.sum() > 30
    assert by["mouth_lower"].mask.sum() > 30
    # partition: mouth pixels moved, none lost or duplicated
    assert sum(p.mask.sum() for p in parts) == 160 * 120
    # mouth demo: half-open moves less than full-open, closed is exact
    for p in parts:
        p.rgba = np.where(p.mask[..., None],
                          np.array([170, 70, 70, 255], np.uint8), 0)
    face = by["face"]
    face.rgba = np.where(face.mask[..., None],
                         np.array([245, 218, 198, 255], np.uint8), 0)
    closed = render_mouth(parts, 0.0).astype(int)
    half = render_mouth(parts, 0.5).astype(int)
    opened = render_mouth(parts, 1.0).astype(int)
    def lip_span(frame):
        red = (frame[..., 0] > 150) & (frame[..., 1] < 100)
        ys = np.nonzero(red[140:200, 80:160])[0]
        return ys.max() - ys.min()
    assert lip_span(opened) > lip_span(half) > lip_span(closed)

    faint, _ = build((232, 205, 188))          # barely darker than skin
    assert not any(n.startswith("mouth") for n in faint)
    stranded, _ = build((170, 70, 70), strand=True)
    assert not any(n.startswith("mouth") for n in stranded)
    seeded, _ = build((245, 218, 198), seeded=True)
    assert {"mouth_upper", "mouth_lower"} <= set(seeded)


def test_accessory_bar_refused_strand_returned():
    # a wide thin shoulder-highlight bar in body (chain luminance,
    # touching the chain) is not reclaimed as a link; a small link
    # fragment in hair is; a thin bright detached strand in
    # accessory returns to the hair it hugs, a link-shaped detached
    # component stays accessory
    from layerlift.live2d import (_reclaim_accessory_components,
                                  _return_detached_accessory_strands)
    h, w = 400, 200
    lum = np.full((h, w), 190.0, np.float32)
    lum[:, 95:115] = 60.0                                  # chain
    acc_m = np.zeros((h, w), bool); acc_m[:, 95:115] = True
    body_m = np.zeros((h, w), bool)
    body_m[250:400, 0:80] = True                           # main mass
    lum[250:400, 0:80] = 12.0
    body_m[100:103, 60:95] = True                          # highlight bar
    lum[100:103, 60:95] = 58.0
    hair_m = np.zeros((h, w), bool)
    hair_m[0:50, 0:60] = True                              # main mass
    lum[0:50, 0:60] = 15.0
    hair_m[150:153, 115:119] = True                        # 12px link frag
    lum[150:153, 115:119] = 62.0
    by = {"accessory": _mk_part("accessory", acc_m),
          "body": _mk_part("body", body_m),
          "hair_front_03": _mk_part("hair_front_03", hair_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _reclaim_accessory_components(by, lum)
    assert by["body"].mask[101, 70]                        # bar refused
    assert by["accessory"].mask[150, 117]                  # frag reclaimed
    assert sum(p.mask.sum() for p in by.values()) == total0
    # detached strand vs link-shaped component in accessory
    acc_m = by["accessory"].mask
    acc_m[50:95, 70:76] = True                             # thin strand
    lum[50:95, 70:76] = 85.0
    acc_m[150:190, 130:152] = True                         # link-shaped
    lum[150:190, 130:152] = 85.0
    hair_m = by["hair_front_03"].mask
    hair_m[40:120, 40:70] = True                           # hair it hugs
    lum[40:120, 40:70] = 18.0
    total0 = sum(p.mask.sum() for p in by.values())
    _return_detached_accessory_strands(by, lum)
    assert by["hair_front_03"].mask[80, 73]                # strand home
    assert by["accessory"].mask[170, 140]                  # link stays
    assert by["accessory"].mask[200, 105]                   # chain stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_eye_lash_interior_gap_filled():
    # uniformly dark eye: the darkest-fifth rule misses the middle
    # stretch of the painted lash line; interior columns whose top
    # run is dark for this eye become lash, partition stays exact
    from layerlift.live2d import _split_eye_detail
    img = np.zeros((120, 160, 4), np.uint8)
    img[..., :3] = (200, 180, 170); img[..., 3] = 255      # skin
    mask = np.zeros((120, 160), bool); mask[40:85, 40:120] = True
    img[40:85, 40:120, :3] = (60, 70, 90)                  # shadowed white
    img[55:80, 70:90, :3] = (25, 30, 45)                   # iris
    img[40:47, 40:120, :3] = (8, 8, 14)                    # lash line
    img[40:47, 55:105, :3] = (40, 45, 55)                  # shadowed stretch
    img[80:84, 50:110, :3] = (15, 14, 20)                  # lower lash
    subs = _split_eye_detail(mask, img)
    assert subs["lash_upper"][42, 60]                      # gap filled
    assert subs["lash_upper"][42, 45]                      # dark end kept
    cols = np.nonzero(subs["lash_upper"].any(0))[0]
    assert len(cols) >= 75                                 # near-continuous
    assert sum(m.sum() for m in subs.values()) == mask.sum()


def test_face_cheek_bundle_moves_neck_shadow_stays():
    # shallow dark tier: a cheek strand bundle (skin-35, touching
    # side hair, above the jaw) moves to hair; same-luminance neck
    # shadow (large, collar-bound) and jaw shadow (below the jaw
    # line) stay in the face
    from layerlift.live2d import _move_face_intrusions
    h = w = 200
    lum = np.full((h, w), 190.0, np.float32)
    face_m = np.zeros((h, w), bool); face_m[40:160, 45:160] = True
    lum[40:160, 45:160] = 150.0                            # skin
    lum[70:85, 140:160] = 115.0                            # cheek bundle
    lum[140:160, 60:110] = 115.0                           # neck shadow
    lum[135:155, 45:65] = 115.0                            # jaw shadow
    side_m = np.zeros((h, w), bool); side_m[40:160, 160:180] = True
    lum[40:160, 160:180] = 20.0
    back_m = np.zeros((h, w), bool); back_m[120:160, 25:45] = True
    lum[120:160, 25:45] = 18.0
    collar_m = np.zeros((h, w), bool); collar_m[160:180, 45:160] = True
    lum[160:180, 45:160] = 130.0
    by = {"face": _mk_part("face", face_m),
          "hair_side_l": _mk_part("hair_side_l", side_m),
          "hair_back": _mk_part("hair_back", back_m),
          "collar": _mk_part("collar", collar_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _move_face_intrusions(by, lum, skin_med=150.0)
    assert by["hair_side_l"].mask[77, 150]                 # bundle out
    assert by["face"].mask[150, 85]                        # neck stays
    assert by["face"].mask[145, 55]                        # jaw stays
    assert by["face"].mask[100, 100]                       # skin stays
    assert sum(p.mask.sum() for p in by.values()) == total0


def test_eye_white_specks_and_completion_stays_in_eye():
    # highlight speck inside iris + hair occluding above the eye:
    # speck folds into iris, white completion must not grow discs
    # under the hair, lower lash interior gap is filled
    from layerlift.live2d import seed_template
    img = _painted_eye_scene()
    img[132:136, 104:108, :3] = (255, 255, 255)   # iris highlight speck
    img[152:156, 120:132, :3] = (90, 70, 70)      # faint lower-lash stretch
    seeds = seed_template(300, 300, [70, 60, 230, 240],
                          include_background=False)
    parts = decompose(img, seeds=seeds, seed_mode="watershed",
                      live2d19=True)
    by = {p.name: p for p in parts}
    assert sum(p.original_px for p in parts) == int((img[..., 3] > 16).sum())
    white = by["eye_r_white"]
    # no invented white above the eye (under hair/brow zone)
    assert not white.completed_mask[:110].any()
    # lower lash spans most of the eye width, no interior hole
    low = by["eye_r_lash_lower"].mask
    cols = np.nonzero(low.any(0))[0]
    assert len(cols) >= 0.8 * (cols.max() - cols.min() + 1)
    # shut blink: iris blue essentially gone, not a blob on the line
    from layerlift import render_blink
    open_f = render_blink(parts, 1.0).astype(int)
    shut_f = render_blink(parts, 0.0).astype(int)
    box = (slice(105, 165), slice(70, 150))
    def blue(f):
        c = f[box][..., :3]
        return int(((c[..., 2] > 150) & (c[..., 0] < 90)).sum())
    assert blue(shut_f) < 0.1 * blue(open_f)
