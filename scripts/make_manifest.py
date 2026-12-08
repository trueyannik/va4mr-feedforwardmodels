"""Create a JSONL manifest of clean fixed-stride groups.

Example:
    python scripts/make_manifest.py --sequences fr1_xyz fr1_desk --size 8 --stride 10 \
        --out outputs/manifests/clean_dev.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from va4mr.data.groups import SequenceCache, fixed_stride_groups, group_overlap, load_group, write_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", required=True, help="short names, e.g. fr1_xyz")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--size", type=int, default=8, help="views per group")
    ap.add_argument("--stride", type=int, default=10, help="frames between consecutive views (30 fps)")
    ap.add_argument("--step", type=int, default=None, help="frames between group starts (default size*stride)")
    ap.add_argument("--max-groups", type=int, default=None, help="per sequence")
    ap.add_argument("--no-overlap", action="store_true", help="skip ground-truth covisibility (faster)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seqs = SequenceCache(args.data_root)
    specs = []
    for name in args.sequences:
        seq = seqs[name]
        new = fixed_stride_groups(seq, size=args.size, stride=args.stride, step=args.step, max_groups=args.max_groups)
        if not args.no_overlap:
            for spec in tqdm(new, desc=f"overlap {name}"):
                spec.info.update(group_overlap(load_group(spec, seqs)))
        print(f"{name}: {len(seq)} frames -> {len(new)} groups")
        specs += new
    write_manifest(specs, args.out)
    print(f"wrote {len(specs)} groups to {Path(args.out)}")


if __name__ == "__main__":
    main()
