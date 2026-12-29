# Changelog
## Unreleased
- Seeded watershed segmentation (`--seed-mode watershed`): every pixel assigned to a marker part, boundaries snap to gradient edges; non-transparent scenes supported by seeding the background and `--drop background` for a transparent cutout. Cumulative flood cost so flat dark masses (hair vs coat) split by nearer marker
- Auto mode anti-fragmentation: 3x3 majority label smoothing, tiny components merged into longest-border neighbour, near-identical adjacent regions merged; coverage 100% instead of dropping confetti
- Fix diffusion completion colours blowing to white/cyan (bool neighbour count), completion comb-teeth spikes along hair strands (opening), and edge wraparound in dilation/diffusion
- Real-art validation: 1259x1259 painterly swing illustration -> 9 parts + cutout in ~20s, 32-frame sway with enclosed-hole and smoothness checks
- ~4x faster on large detailed images (46s -> ~11s at 2070x1128, same parts): run-length components, cropped diffusion, float32 preview
- PSD layers cropped to bounding boxes (150MB -> small on large canvases); contact sheet crops parts so small pieces are visible
- README: measured timing + detailed-art/text fragmentation limit
## 0.1.0
- Auto colour-region decomposition + seeded region growing
- Occlusion completion by diffusion fill, labelled per part in manifest
- Pure-Python layered PSD writer (Cubism/Photoshop/Krita import)
- Parts pack: aligned PNGs, contact sheet, manifest with pivots/bboxes
- Sway demo with hole/smoothness verification
