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
