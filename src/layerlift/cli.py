import argparse
import json
import sys
from pathlib import Path

from .core import decompose, load_rgba, write_pack
from .live2d import seed_template


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layerlift",
        description="One transparent character PNG -> Live2D parts + Cubism-ready PSD (CPU only)")
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default="layerlift_out")
    ap.add_argument("--seeds", help="JSON seed file [{name, points:[[x,y],...]}] for precise splitting")
    ap.add_argument("--seed-mode", choices=["grow", "watershed"], default="grow",
                    help="watershed: assign every pixel to a seed part (painterly art / "
                         "non-transparent scenes; seed the background too)")
    ap.add_argument("--preset", choices=["live2d19"],
                    help="live2d19: 19-layer standard seed template anchored on "
                         "--face-box, run as watershed (background/accessory seeds "
                         "only on opaque scenes)")
    ap.add_argument("--face-box", help="x0,y0,x1,y1 face box for --preset live2d19 "
                                       "(default: centred portrait estimate)")
    ap.add_argument("--template-out",
                    help="write the live2d19 seed template JSON here and exit, "
                         "so points can be nudged onto the actual features")
    ap.add_argument("--refine19", action="store_true",
                    help="refine coarse parts toward the 19-layer standard "
                         "(eyes/brows left-right, brows from face, nose/mouth face-baked, "
                         "front hair in 3 clusters)")
    ap.add_argument("--drop", default="",
                    help="comma-separated part names to drop after segmentation, "
                         "e.g. --drop background for a transparent cutout")
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--colors", type=int, default=14)
    ap.add_argument("--bleed", type=int, default=14, help="occlusion-completion reach in px")
    ap.add_argument("--blink", action="store_true",
                    help="also write blink.gif: ParamEye*Open demo cycle "
                         "(upper lash travels down over white/iris)")
    ap.add_argument("--mouth", action="store_true",
                    help="also write mouth.gif: ParamMouthOpenY demo "
                         "through the 0/0.5/1 keyforms (only moves "
                         "when a mouth layer was split)")
    ap.add_argument("--sway", action="store_true",
                    help="also write sway.gif: seamless 2s puppet-pin "
                         "pingpong loop (hair lag/travel, skirt ripple, "
                         "body drift; root pins fixed)")
    ap.add_argument("--overall", action="store_true",
                    help="also write overall.gif: the whole idle in "
                         "one seamless 4s loop -- hair/skirt/chain "
                         "sway and the blink together")
    ap.add_argument("--sway-frames", type=int, default=48,
                    help="frames per sway loop (default 48, ~24fps)")
    ap.add_argument("--no-edge-refine", action="store_true",
                    help="keep hard mask edges (default: guided-filter soft alpha)")
    args = ap.parse_args(argv)
    try:
        rgba = load_rgba(args.image)
        h, w = rgba.shape[:2]
        opaque_scene = float((rgba[..., 3] > 16).mean()) > 0.98
        face_box = None
        if args.face_box:
            face_box = [float(v) for v in args.face_box.split(",")]
            if len(face_box) != 4:
                raise ValueError("--face-box needs x0,y0,x1,y1")
        if args.template_out:
            template = seed_template(w, h, face_box,
                                     include_background=opaque_scene)
            Path(args.template_out).write_text(
                json.dumps(template, indent=1, ensure_ascii=False))
            print(f"{len(template)}-part live2d19 seed template -> {args.template_out}")
            print("nudge points onto the features, then: "
                  f"layerlift {args.image} --seeds {args.template_out} "
                  "--seed-mode watershed")
            return 0
        seeds = json.loads(Path(args.seeds).read_text()) if args.seeds else None
        seed_mode = args.seed_mode
        if args.preset == "live2d19" and not seeds:
            seeds = seed_template(w, h, face_box,
                                  include_background=opaque_scene)
            seed_mode = "watershed"
        parts = decompose(rgba, seeds=seeds, bleed=args.bleed,
                          seed_mode=seed_mode,
                          edge_refine=not args.no_edge_refine,
                          live2d19=args.refine19 or args.preset == "live2d19",
                          drop=[d for d in args.drop.split(",") if d],
                          **({} if seeds else {"max_parts": args.parts, "colors": args.colors}))
        man = write_pack(parts, rgba, Path(args.out))
        if args.blink:
            from .live2d import write_blink_gif
            write_blink_gif(parts, Path(args.out) / "blink.gif")
        if args.mouth:
            from .live2d import write_mouth_gif
            write_mouth_gif(parts, Path(args.out) / "mouth.gif")
            if not any(p.name.startswith("mouth") for p in parts):
                print("note: no mouth layer split (face-baked), "
                      "mouth.gif is static")
        if args.sway:
            from .live2d import write_sway_gif
            write_sway_gif(parts, Path(args.out) / "sway.gif",
                           frames=max(8, args.sway_frames))
        if args.overall:
            from .live2d import write_overall_gif
            write_overall_gif(parts, Path(args.out) / "overall.gif")
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in man["parts"]:
        print(f"{p['order_back_to_front']:02d} {p['name']:<16} original {p['original_px']:>7}px"
              f"  completed {p['completed_px']:>6}px ({p['completed_pct']}%, invented)")
    if man["missing_standard_parts"]:
        print("missing standard parts: " + ", ".join(man["missing_standard_parts"]))
    print(f"\n{len(parts)} parts -> {args.out}/character.psd + parts/ + contact_sheet.png"
          " + manifest.json + parameters.json + character.physics3.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
