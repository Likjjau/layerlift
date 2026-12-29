import argparse
import json
import sys
from pathlib import Path

from .core import decompose, load_rgba, write_pack


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layerlift",
        description="One transparent character PNG -> Live2D parts + Cubism-ready PSD (CPU only)")
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default="layerlift_out")
    ap.add_argument("--seeds", help="JSON seed file [{name, points:[[x,y],...]}] for precise splitting")
    ap.add_argument("--seed-mode", choices=["grow", "watershed"], default="grow",
                    help="watershed: assign every pixel to a seed part (painterly art / "
                         "non-transparent scenes; seed the background too)")
    ap.add_argument("--drop", default="",
                    help="comma-separated part names to drop after segmentation, "
                         "e.g. --drop background for a transparent cutout")
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--colors", type=int, default=14)
    ap.add_argument("--bleed", type=int, default=14, help="occlusion-completion reach in px")
    args = ap.parse_args(argv)
    try:
        rgba = load_rgba(args.image)
        seeds = json.loads(Path(args.seeds).read_text()) if args.seeds else None
        parts = decompose(rgba, seeds=seeds, bleed=args.bleed,
                          seed_mode=args.seed_mode,
                          drop=[d for d in args.drop.split(",") if d],
                          **({} if seeds else {"max_parts": args.parts, "colors": args.colors}))
        man = write_pack(parts, rgba, Path(args.out))
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in man["parts"]:
        print(f"{p['order_back_to_front']:02d} {p['name']:<16} original {p['original_px']:>7}px"
              f"  completed {p['completed_px']:>6}px ({p['completed_pct']}%, invented)")
    print(f"\n{len(parts)} parts -> {args.out}/character.psd + parts/ + contact_sheet.png + manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
