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
    parts = decompose(rgba, seeds=SEEDS)
    for p in parts:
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
    # recomposite completed layers back-to-front == original where visible
    parts = decompose(rgba, seeds=SEEDS)
    canvas = np.zeros_like(rgba)
    for p in parts:
        m = p.rgba[..., 3] > 16
        canvas[m] = p.rgba[m]
    visible = rgba[..., 3] > 16
    same = (np.abs(canvas[visible].astype(int) - rgba[visible].astype(int)) <= 2).all(1)
    assert same.mean() > 0.97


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
