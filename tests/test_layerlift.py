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
    # demo eyes are flat solid colour: honest iris-only, no fake white
    for want in ("eye_r_iris", "eye_l_iris", "brow_r", "brow_l", "nose",
                 "mouth_upper", "mouth_lower", "hair_side_r", "hair_side_l",
                 "hair_front_01", "hair_front_02", "hair_front_03", "collar"):
        assert want in names, want
    assert "eyes" not in names and "hair_front" not in names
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
    assert len(ids) == 21 and "ParamAngleX" in ids and "ParamHairFront" in ids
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
    assert len(_json.loads(tpl.read_text())) == 19
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "--preset", "live2d19",
                 "--face-box", "105,90,195,190"]) == 0
    man = _json.loads((out / "manifest.json").read_text())
    assert len(man["parts"]) >= 19  # eye slots may split into sub-layers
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


def test_accessory_template_traces_full_chain():
    # accessory seed is a long stroke, not one point: a single seed
    # only claimed the top segment of a swing chain on real art
    from layerlift import seed_template
    seeds = seed_template(1259, 1259, face_box=[630, 390, 890, 650])
    acc = next(s for s in seeds if s["name"] == "accessory")
    ys = [pt[1] for stroke in acc["strokes"] for pt in stroke]
    assert max(ys) - min(ys) > 0.4 * 1259
    assert acc["radius"] >= 60


def test_face_cleaning_trims_patches_and_strands():
    # skin patch mouth -> painted line only; strand baked into face
    # moves to front hair; no pixel lost
    from layerlift.core import Part
    from layerlift.live2d import _clean_face_features
    h = w = 200
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = (200, 170, 150); img[..., 3] = 255
    img[148:152, 80:121, :3] = (90, 50, 50)      # mouth line
    img[60:130, 99:101, :3] = (25, 25, 35)       # strand over face
    def mk(name, mask):
        return Part(name, mask, np.zeros((h, w, 4), np.uint8),
                    np.zeros((h, w), bool))
    face_m = np.zeros((h, w), bool); face_m[40:170, 50:150] = True
    mouth_m = np.zeros((h, w), bool); mouth_m[135:165, 70:130] = True
    face_m &= ~mouth_m
    hair_m = np.zeros((h, w), bool); hair_m[0:40, 50:150] = True
    by = {"face": mk("face", face_m), "mouth_upper": mk("mouth_upper", mouth_m),
          "hair_front_02": mk("hair_front_02", hair_m)}
    total0 = sum(p.mask.sum() for p in by.values())
    _clean_face_features(by, img)
    assert by["mouth_upper"].mask.sum() < mouth_m.sum() * 0.6
    assert by["mouth_upper"].mask[150, 100]          # line kept
    assert not by["face"].mask[100, 100]             # strand moved out
    assert by["hair_front_02"].mask[100, 100]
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
