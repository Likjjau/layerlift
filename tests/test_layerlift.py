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
        interior = _erode(p.mask, 2)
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
    # anatomy fractions: brow above eye above nose above mouth
    ys = [by[n]["points"][0][1] for n in
          ("brow_r", "eye_r", "nose", "mouth_upper", "mouth_lower")]
    assert ys == sorted(ys)
    assert by["eye_r"]["radius"] > 0 and by["eye_r"]["strokes"]
    # transparent cutout: no background/accessory seeds on transparency
    cut = seed_template(1000, 1200, include_background=False)
    assert len(cut) == 17
    assert "background" not in {s["name"] for s in cut}


def test_refine_to_live2d19_splits_coarse(rgba):
    parts = decompose(rgba, seeds=SEEDS, live2d19=True)
    names = [p.name for p in parts]
    for want in ("eye_r", "eye_l", "brow_r", "brow_l", "nose",
                 "mouth_upper", "mouth_lower", "hair_side_r", "hair_side_l",
                 "hair_front_01", "hair_front_02", "hair_front_03", "collar"):
        assert want in names, want
    assert "eyes" not in names and "hair_front" not in names
    # screen-left eye is character-right, and it sits left of eye_l
    eye_r = next(p for p in parts if p.name == "eye_r")
    eye_l = next(p for p in parts if p.name == "eye_l")
    assert eye_r.pivot()[0] < eye_l.pivot()[0]
    # no original pixel lost or double-claimed by refinement
    total = sum(p.original_px for p in parts)
    assert total == int((rgba[..., 3] > 16).sum())
    # back-to-front standard order
    from layerlift import LIVE2D19_PARTS
    idx = [LIVE2D19_PARTS.index(n) for n in names if n in LIVE2D19_PARTS]
    assert idx == sorted(idx)


def test_parameters_and_physics_config(rgba, tmp_path):
    import json as _json
    parts = decompose(rgba, seeds=SEEDS, live2d19=True)
    man = write_pack(parts, rgba, tmp_path)
    params = _json.loads((tmp_path / "parameters.json").read_text())
    ids = [p["id"] for p in params["parameters"]]
    assert len(ids) == 21 and "ParamAngleX" in ids and "ParamHairFront" in ids
    assert params["part_bindings"]["eye_r"][0] == "ParamEyeROpen"
    assert params["part_bindings"]["eye_l"][0] == "ParamEyeLOpen"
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
    assert len(_json.loads(tpl.read_text())) == 19
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "--preset", "live2d19",
                 "--face-box", "105,90,195,190"]) == 0
    man = _json.loads((out / "manifest.json").read_text())
    assert len(man["parts"]) == 19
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
