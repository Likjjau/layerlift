# Changelog
## Unreleased
- Live2D 19-layer standard in the tool (`src/layerlift/live2d.py`): `--preset live2d19 --face-box x0,y0,x1,y1` seed template (eye_r/eye_l, brow_r/brow_l, nose, mouth_upper/lower, hair_side_r/l, hair_front_01..03; character's own left/right, strokes+radius on thin features), `--template-out` to dump/nudge seeds, `--refine19` to split coarse parts (eyes/brows left-right, brow/nose/mouth carved from face, front hair 3 clusters, side hair, collar); every pack now also writes `parameters.json` (21 standard parameters, deformer hierarchy, per-part bindings, missing-standard-parts + unverified QA list) and `character.physics3.json` (draft pendulum group per hair mass, front lighter/back heavier); manifest gains `missing_standard_parts`. Preset-only on the 1259x1259 swing illustration: 19 parts ~32s, recomposite mean 0.08/255; brow/mouth still skin patches where features are faint, template seeds want nudging. 19 tests
- Fix watershed leaving unclaimed pockets enclosed by radius-restricted parts (found via preset body/skirt radius on real art: 1369px uncovered); unclaimed pixels now fill from the nearest claimed label, partition covers 100%
- Guided-filter edge refinement in core (pure numpy, zero new deps): soft alpha snapped to painted edges, own-colour fringe decontamination, interior original RGB/alpha untouched, back-most part never loses alpha, invented fringe labelled `edge_px` in manifest; `--no-edge-refine` opt-out. Tuned (radius 2, band 2, eps 0.002, contrast 1.5) on flat demo + 1259x1259 swing illustration: recomposite mean error 0.08/255, stair-steps gone, no halo; 14 tests
- docs/live2d-notes.md: Live2D part/naming/parameter/physics standard (19-layer half-body minimum, character-left/right naming) the split now targets
- Watershed quality pass from real-art review: squared-gradient edge barrier + seed-colour model so boundaries snap to painted edges (dark hair / pale face) instead of cutting by seed proximity; seed `strokes` (polylines) and per-part `radius` for thin structures (chains/ropes/eyes cannot swallow sky wedges); per-part `bleed` override; tiny seed-less island cleanup; contact sheet labels parts and shows invented completion translucent. Re-ran the 1259x1259 swing illustration: eyes now split as eyes (15.0k px, was a face band), chain 21.5k->34.0k px as complete thin links incl. rope, face/hair edges follow the painting; 32-frame sway max 14px raw pinholes filled, no pops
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
