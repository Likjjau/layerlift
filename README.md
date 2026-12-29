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
```

`seeds.json`: `[{"name":"hair_front","points":[[240,105]]}, {"name":"face","points":[[240,235]]}, ...]`
list back-to-front. / 按从后到前的顺序列部件，每部件给几个点。

Output / 输出：

- `character.psd` — layered PSD, import into Cubism Editor / Photoshop / Krita
- `parts/NN_name.png` — full-canvas aligned transparent parts
- `contact_sheet.png` — all parts at a glance
- `manifest.json` — per part: bbox, pivot, original vs **completed (invented)** pixels

## How it works / 原理

1. **Segment** — auto: k-means colour clustering + connected components
   (majority smoothing + small/similar-region merging, so detailed art
   does not shatter into confetti and coverage is 100%); seed: region
   growing from your points; watershed: priority flood over the image
   gradient from your markers, boundaries snap to colour edges and
   every pixel lands in exactly one part. Original pixels are never altered.
2. **Complete occlusions** — each part is extended *under* the parts drawn
   in front of it by diffusion fill, so moving it in Cubism does not reveal
   a hole. Completed pixels are counted and labelled in the manifest.
3. **Export** — a pure-Python PSD writer (no psd-tools) emits the layer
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
python -m pytest tests/ -q   # 11 tests
```

MIT © Lik
