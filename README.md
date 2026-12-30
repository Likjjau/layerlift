# layerlift 🎨

**One transparent character PNG → Live2D parts + a Cubism-ready layered PSD.
CPU only. No GPU, no API key, no model download, no paid service.**

**一张透明底角色图 → Live2D 部件包 + 可导入 Cubism 的分层 PSD。
纯 CPU，不要显卡、不要 API key、不要下载模型、不要付费。**

Existing routes are heavy: See-through needs ~12–16 GB VRAM, and the
image-to-Live2D pipelines chain paid image APIs, a JVM rigging engine and
Cubism Core. layerlift is the opposite trade: classical segmentation +
reflection occlusion-completion (补图) that runs anywhere (seconds on flat art;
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
# (eye_r/eye_l, brow_r/brow_l, hair_side_r/l,
# hair_front_01..03, ...; left/right is the character's own)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 -o out/
# + blink.gif demo (ParamEye*Open cycle: upper lash travels down
# over squashing white/iris -- check the eye split before rigging)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 --blink -o out/
# + mouth.gif demo (ParamMouthOpenY 0 -> 0.5 -> 1 keyforms; only
# moves when a mouth layer was split -- see below)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 --mouth -o out/
# + sway.gif: seamless 2s puppet-pin pingpong loop (AE-tutorial style:
# root pin fixed, hair strands lag + bend root->tip, skirt hem ripple)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 --sway -o out/
# + overall.gif: the whole idle in one seamless ~4s loop -- hair/
# skirt/chain sway AND the blink in the same frames (not eyes-only)
layerlift scene.png --preset live2d19 --face-box 600,400,960,640 --overall -o out/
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
- `parameters.json` — standard 19-parameter plan (Angle/Eye/Brow/Body/Breath/Hair; +ParamMouthOpenY/Form only when a mouth layer was split, nose face-baked), deformer hierarchy, per-part parameter bindings, a `blink_plan` (EyeBlink group, iris→white clipping pairs) and a `rig_plan`: the manual-mesh facial route — sparse outline-traced mesh budgets per part (never dense auto mesh; ~300 vertices estimated on the demo pack, ~600 on the 22-part swing scene), measured deform-path anchors (mouth left/centre/right corners, eye inner/centre/outer), moderate deform-path width scaled to the part at hardness 50, **two** eye-open keyforms (0/1) and **three** mouth-open keyforms (0/0.5/1, the half-open keyform stops lip lines flipping). A plan only: meshes/keyforms are Cubism work, no .moc3
- eyes split into `eye_r/l_white` + `eye_r/l_iris` + `eye_r/l_lash_upper/lower` (22 parts total on the swing scene) so a blink keyform is possible: upper lash travels down, iris clips to white. Classification is relative to the eye — on shadowed art the "white" is dark blue-grey and mostly invented completion under the iris (~80% on the swing scene, labelled in the manifest); a flat solid-colour eye stays honest iris-only. `--blink` writes a demo GIF; the closed-eye arc is the painted upper lash in motion, not a drawn closed eye
- mouth splits into `mouth_upper`/`mouth_lower` only on evidence: a confident painted mouth line/blob centred in the lower face (clearly darker/more saturated than skin, much wider than tall), or an explicitly seeded `mouth`/`mouth_upper`/`mouth_lower`. Flat/simple art gets a movable mouth; a faint shadowed mouth or a diagonal hair strand stays face-baked instead of becoming a skin patch, and then no mouth parameters are emitted (`rig_plan.mouth.status: face_baked`). No mouth interior is invented: opening reveals completed face skin unless you paint/seed `mouth_interior`. `--mouth` writes the open/close demo GIF
- `--sway` writes `sway.gif` (48 frames, ~24fps, 2s seamless pingpong loop) and `parameters.json` gains a `sway_plan` (per-part puppet pins root/mid/tip, amplitude, lag, roundness, root->tip travel). Motion follows the PS-split + AE puppet-pin workflow: root pins fixed, tip pins full amplitude, sine-sampled pingpong with easy ease (velocity zero at extremes), per-strand lag plus phase travel so bends run down the hair instead of swinging rigid, skirt hem ripple, body/arm drift, head parts share one rigid field so face/eyes/brows never tear, background still. The sway renderer extends the backdrop under the character (invented colour propagation, render-only; PSD layers untouched) so swaying parts never reveal transparency. Demo renderer, not Cubism keyforms/physics
- `--overall` writes `overall.gif` (96 frames, ~24fps, ~4s seamless loop): two sway pingpong cycles with one blink (close fast, hold, open slower) inside them, eye layers blink-warped then carried by the rigid head sway field. Separate `--blink`/`--sway` GIFs each freeze the other system; this is the combined idle check
- `character.physics3.json` — physics draft, one pendulum group per hair mass (front lighter, back longer/heavier). Import and tune in Cubism; unverified in runtime

## How it works / 原理

1. **Segment** — auto: k-means colour clustering + connected components
   (majority smoothing + small/similar-region merging, so detailed art
   does not shatter into confetti and coverage is 100%); seed: region
   growing from your points; watershed: edge-snapping flood (squared gradient + seed colours; seeds may add `strokes` polylines, `radius` for thin parts, per-part `bleed`) over the image
   gradient from your markers, boundaries snap to colour edges and
   every pixel lands in exactly one part. Original RGB is never altered.
2. **Complete occlusions (补图)** — lifting a part out exposes painting
   that was never drawn (forehead under bangs, body under collar, scene
   under the character). Each part is extended *under* the parts drawn in
   front of it by continuing its own painting across the boundary:
   shading gradient extrapolated along the boundary normal, strand/fold
   texture reflected from inside the part (fading with depth), diffusion
   only as fallback, and the background completed as a full plate under
   the whole silhouette. Moving a part in Cubism reveals invented
   painting, not a hole or a grey smear. Completed pixels are counted
   and labelled in the manifest.
3. **Refine edges** — colour guided filter at strand scale (pure numpy, painting as guide, radius 1) turns
   hard mask edges into soft alpha that follows painted edges instead of
   stair-stepping; fringe colour comes from the part's own pixels
   (decontamination, no neighbour halo), interior pixels untouched.
   `--no-edge-refine` keeps hard edges. / 导向滤波软化边缘，贴画边不锯齿。
4. **Export** — a pure-Python PSD writer (no psd-tools) emits the layer
   stack bottom-first, the order Cubism expects.

## Honest limits / 说清楚的局限

- **Completed areas are invented approximations**, not recovered artwork.
  A flat image does not contain the forehead under the bangs; reflection
  fill gives you a plausible skin-textured extension to rig against,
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
  22 parts, recomposite mean error 0.13/255, no uncovered pixels.
  The nose stays baked into the face layer, and so does the mouth
  on this shadowed scene (forcing it out only makes skin patches;
  on flat art with a painted mouth line it splits upper/lower);
  brows are thin
  fitted arc bands, and a long accessory's terminal shoulder wedge
  returns to the body. Body/skirt boundaries are still geometric.
  Hand-placed seeds remain the precise route. `--refine19` carves
  brows from the face by anatomy fractions, merges any coarse nose
  split back into the face, and splits the mouth only when the
  painted line is confidently there.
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
python -m pytest tests/ -q   # 38 tests
```

MIT © Lik
