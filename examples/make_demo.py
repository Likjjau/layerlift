"""Synthetic character with KNOWN layers -> decompose -> sway test.

Draws a flat character (back hair, face, eyes, front hair, dress, legs)
on transparency, runs layerlift, then animates the parts with a sine
sway (front hair / eyes move over face) and checks every frame:
no transparent holes inside the silhouette, frame-to-frame change is
smooth (no pops).  Writes demo.gif + pack to layerlift_demo/.
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from layerlift import decompose, write_pack  # noqa: E402

W, H = 480, 640


def draw_character():
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([150, 60, 330, 420], 90, fill=(70, 45, 110, 255))      # back hair
    d.rectangle([205, 470, 235, 600], fill=(255, 214, 190, 255))               # legs
    d.rectangle([248, 470, 278, 600], fill=(255, 214, 190, 255))
    d.polygon([(240, 300), (160, 500), (320, 500)], fill=(200, 60, 90, 255))   # dress
    d.ellipse([175, 95, 305, 255], fill=(255, 224, 200, 255))                  # face
    d.ellipse([205, 165, 228, 200], fill=(40, 90, 200, 255))                   # eyes
    d.ellipse([255, 165, 278, 200], fill=(40, 90, 200, 255))
    d.arc([225, 205, 258, 232], 15, 165, fill=(170, 70, 70, 255), width=4)     # mouth
    d.pieslice([165, 70, 315, 215], 180, 360, fill=(95, 65, 150, 255))         # front hair
    d.rectangle([165, 140, 185, 300], fill=(95, 65, 150, 255))
    d.rectangle([295, 140, 315, 300], fill=(95, 65, 150, 255))
    return im


def main():
    out = Path("layerlift_demo")
    out.mkdir(exist_ok=True)
    im = draw_character()
    im.save(out / "character.png")
    rgba = np.asarray(im).copy()
    seeds = [
        {"name": "hair_back", "points": [[165, 350], [315, 350]]},
        {"name": "legs", "points": [[220, 550], [263, 550]]},
        {"name": "dress", "points": [[240, 450]]},
        {"name": "face", "points": [[240, 235]]},
        {"name": "eyes", "points": [[216, 182], [266, 182]]},
        {"name": "hair_front", "points": [[240, 105], [175, 220], [305, 220]]},
    ]
    parts = decompose(rgba, seeds=seeds, bleed=18)
    man = write_pack(parts, rgba, out)
    for p in man["parts"]:
        print(p["name"], "original", p["original_px"], "completed", p["completed_px"])

    # sway test: front parts drift +-6px, check holes + smoothness
    frames, prev, diffs = [], None, []
    base_alpha = rgba[..., 3] > 16
    for f in range(24):
        t = f / 24 * 2 * math.pi
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for p in parts:
            dx = int(round(6 * math.sin(t))) if p.name in ("hair_front", "eyes") else \
                 int(round(3 * math.sin(t))) if p.name == "face" else 0
            layer = Image.fromarray(p.rgba)
            canvas.alpha_composite(layer, (dx, 0))
        arr = np.asarray(canvas)
        holes = int((base_alpha & (arr[..., 3] <= 16)).sum())
        if prev is not None:
            diffs.append(float(np.abs(arr.astype(int) - prev.astype(int)).mean()))
        prev = arr.astype(int)
        bg = Image.new("RGBA", (W, H), (36, 36, 44, 255))
        bg.alpha_composite(canvas)
        frames.append(bg.convert("RGB"))
        print(f"frame {f:02d} holes={holes}")
        assert holes < 400, f"frame {f}: {holes} hole px -- completion failed"
    assert max(diffs) < 3 * (sum(diffs) / len(diffs)) + 1, "motion pops detected"
    frames[0].save(out / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=60, loop=0)
    print(f"sway OK: max frame diff {max(diffs):.2f}, mean {sum(diffs)/len(diffs):.2f}"
          f" -> {out}/demo.gif, {out}/character.psd")


if __name__ == "__main__":
    main()
