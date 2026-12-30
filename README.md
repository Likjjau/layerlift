# layerlift 🎨

**One transparent character PNG → Live2D parts + a Cubism-ready layered PSD.
CPU only. No GPU, no API key, no model download, no paid service.**

**一张透明底角色图 → Live2D 部件包 + 可导入 Cubism 的分层 PSD。
纯 CPU，不要显卡、不要 API key、不要下载模型、不要付费。**

Existing routes are heavy: See-through needs ~12–16 GB VRAM, and the
image-to-Live2D pipelines chain paid image APIs, a JVM rigging engine and
Cubism Core. layerlift is the opposite trade: classical segmentation +
diffusion occlusion-completion that runs anywhere (seconds on flat art;
~20 s measured on a detailed 1259×1259 painterly scene), and is
honest about what it invents.

现有方案都很重：See-through 要 12–16GB 显存，各种图生 Live2D 流水线要
付费图像 API + JVM 绑骨引擎 + Cubism Core。layerlift 反过来：经典分割 +
扩散遮挡补全，平涂角色图几秒跑完（2070×1128 细节图实测约 11 秒），并且把「哪些像素是编的」写清楚。

## Install / 安装

```bash
pip install git+https://github.com/Likjjau/layerlift.git
# deps: numpy + Pillow only / 依赖只有 numpy + Pillow
```

## Usage / 用法

```bash
# auto mode: colour-region split, heuristic names
layerlift character.png -o out/

# seed mode (precise): you click rough points per part, it grows regions
layerlift character.png --seeds seeds.json -o out/

# painterly art / non-transparent scene: seeded watershed assigns every
# pixel to a part; seed the background too, drop it for a cutout
layerlift scene.png --seeds seeds.json --seed-mode watershed --drop background -o out/

# 19-layer Live2D standard preset: seed template anchored on a face box
# (eye_r/eye_l, brow_r/brow_l, nose, mouth_upper/lower, hair_side_r/l,
# hair_front_01..03, ...; left/right is the character's own)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 -o out/
# + blink.gif demo (ParamEye*Open cycle: upper lash travels down
# over squashing white/iris -- check the eye split before rigging)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 --blink -o out/
# dump the template, nudge points onto the actual features, rerun precise:
layerlift scene.png --template-out seeds.json --face-box 600,400,960,640
# or refine a coarse auto/seed split toward the 19 layers:
layerlift character.png --refine19 -o out/
```

`seeds.json`: `[{"name":"hair_front","points":[[240,105]]}, {"name":"face","points":[[240,235]]}, ...]`
list back-to-front. / 按从后到前的顺序列部件，每部件给几个点。

Output / 输出：

- `character.psd` — layered PSD, import into Cubism Editor / Photoshop / Krita
- `parts/NN_name.png` — full-canvas aligned transparent parts
- `contact_sheet.png` — all parts at a glance
- `manifest.json` — per part: bbox, pivot, original vs **completed (invented)** pixels, plus `edge_px` invented anti-alias fringe and `missing_standard_parts`
- `parameters.json` — standard 21-parameter plan (Angle/Eye/Brow/Mouth/Body/Breath/Hair), deformer hierarchy, per-part parameter bindings, plus a `blink_plan` (EyeBlink group, iris→white clipping pairs, keyform notes). A plan only: keyforms are Cubism work, no .moc3
- eyes split into `eye_r/l_white` + `eye_r/l_iris` + `eye_r/l_lash_upper/lower` (25 parts total on the swing scene) so a blink keyform is possible: upper lash travels down, iris clips to white. Classification is relative to the eye — on shadowed art the "white" is dark blue-grey and mostly invented completion under the iris (86% on the swing scene, labelled in the manifest); a flat solid-colour eye stays honest iris-only. `--blink` writes a demo GIF; the closed-eye arc is the painted upper lash in motion, not a drawn closed eye
- `character.physics3.json` — physics draft, one pendulum group per hair mass (front lighter, back longer/heavier). Import and tune in Cubism; unverified in runtime

## How it works / 原理

1. **Segment** — auto: k-means colour clustering + connected components
   (majority smoothing + small/similar-region merging, so detailed art
   does not shatter into confetti and coverage is 100%); seed: region
   growing from your points; watershed: edge-snapping flood (squared gradient + seed colours; seeds may add `strokes` polylines, `radius` for thin parts, per-part `bleed`) over the image
   gradient from your markers, boundaries snap to colour edges and
   every pixel lands in exactly one part. Original RGB is never altered.
2. **Complete occlusions** — each part is extended *under* the parts drawn
   in front of it by diffusion fill, so moving it in Cubism does not reveal
   a hole. Completed pixels are counted and labelled in the manifest.
3. **Refine edges** — colour guided filter at strand scale (pure numpy, painting as guide, radius 1) turns
   hard mask edges into soft alpha that follows painted edges instead of
   stair-stepping; fringe colour comes from the part's own pixels
   (decontamination, no neighbour halo), interior pixels untouched.
   `--no-edge-refine` keeps hard edges. / 导向滤波软化边缘，贴画边不锯齿。
4. **Export** — a pure-Python PSD writer (no psd-tools) emits the layer
   stack bottom-first, the order Cubism expects.

## Honest limits / 说清楚的局限

- **Completed areas are invented approximations**, not recovered artwork.
  A flat image does not contain the forehead under the bangs; diffusion
  fill gives you a plausible skin-coloured extension to rig against,
  not the artist's original. Check `completed_pct` per part.
- **Auto naming is a heuristic** and will sometimes mislabel (front hair
  called "eyes"). Use seed mode when names/order matter — it is exact.
- Auto mode wants **transparent-background, flat-colour-ish** art.
  Finished painterly illustrations and non-transparent scenes work via
  watershed seeds (background as its own part) — measured on a
  1259×1259 blue-tone swing illustration: clean cutout, 9 parts,
  ~20 s. Subtle features in shadow (eyes under bangs) still split
  approximately; check the contact sheet.
- This makes the **parts**, not the rig: meshing, deformers and physics
  are still Cubism work. It gets you to the starting line in seconds,
  for free, on any laptop.
- The `live2d19` preset is a **template**, not face detection: give it a
  face box, and expect to nudge seeds (`--template-out`) on finished
  illustrations. Measured preset-only on the 1259×1259 swing scene:
  19 parts in ~26 s, recomposite mean error 0.06/255, no uncovered
  pixels — but brow/mouth patches are skin where the painted feature
  is too faint, and body/skirt boundaries are geometric. Hand-placed
  seeds remain the precise route. `--refine19` carves brow/nose/mouth
  from the face by anatomy fractions; carved patches are reassigned
  original pixels, not recovered features.
- PSD channels are stored raw but cropped to each layer's bounding box.
  Measured on a detailed 2070×1128 transparent banner (auto mode):
  ~11 s end to end; detailed shading/text fragments into colour regions,
  so seed mode is the route for finished illustrations.

## Demo / 演示

```bash
python examples/make_demo.py
```

Draws a synthetic character with known layers, decomposes it, then
animates a 24-frame sway (front hair/eyes drifting over the face) and
asserts: **zero transparent holes** inside the silhouette every frame,
and smooth frame-to-frame change (no pops). Writes `layerlift_demo/demo.gif`.

## Development / 开发

```bash
pip install pytest numpy Pillow
python -m pytest tests/ -q   # 27 tests
```

MIT © Lik
