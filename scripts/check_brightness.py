#!/usr/bin/env python3
"""Do the matching-based scores fail on ETH3D because its images are dark?

An explanation made after the main run, not a result: it changes the input of the scores
with the test data in view. The SIFT-based scores are computed again from the stored
predicted cameras, once on the images as recorded (must reproduce the stored scores) and
once on brightened images: every image is multiplied so that its 99th percentile becomes 255
(at most 10x). The model is not run again; its predictions stay those for the dark images.

    python scripts/check_brightness.py --data-root data/eth3d_slam --model vggt --out results/eth3d/brightness_vggt.csv
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_detection import load  # noqa: E402
from evaluate_transfer import TUM_SELECTION  # noqa: E402

from va4mr.cameras import cameras_of, load_cameras  # noqa: E402
from va4mr.data.groups import SequenceCache, load_group, read_manifest  # noqa: E402
from va4mr.detection import auroc, orient  # noqa: E402
from va4mr.geometry import invert_se3  # noqa: E402
from va4mr.image_ops import pi3_resize_transform, vggt_crop_transform  # noqa: E402
from va4mr.scores import GROUP_DIRECTIONS  # noqa: E402
from va4mr.scores.image_scores import image_scores  # noqa: E402

FAMILIES = {"epipolar": "epipolar check", "two-view ref.": "two-view reference", "input-only": "images only"}


def brighten(img: np.ndarray) -> np.ndarray:
    gain = min(255.0 / max(float(np.percentile(img, 99)), 1.0), 10.0)
    return np.clip(np.rint(img * max(gain, 1.0)), 0, 255).astype(np.uint8)


def work(job: tuple) -> list[dict]:
    import cv2

    cv2.setNumThreads(1)
    data_root, model, columns, items = job
    transform = {"vggt": vggt_crop_transform, "pi3": pi3_resize_transform}[model]
    seqs, rows = SequenceCache(data_root), []
    for spec, w2c, K in items:
        images = load_group(spec, seqs).images
        h, w = images[0].shape[:2]
        pred = SimpleNamespace(size=len(K), w2c=w2c, c2w=invert_se3(w2c), K=K, transform=transform(w, h))
        row = {"group_id": spec.group_id}
        for name, ims in (("recorded", images), ("brightened", [brighten(im) for im in images])):
            g, _ = image_scores(pred, ims)
            row.update({f"{name}:{c}": g[c] for c in columns})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", choices=["vggt", "pi3"], required=True)
    ap.add_argument("--runs", type=Path, default=Path("results/eth3d"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    selected = json.loads(Path(TUM_SELECTION[args.model][0]).read_text())["dev_selected"]
    cols = {f: selected[f] for f in FAMILIES}
    df = load(args.runs, args.model)
    df = df[~df.is_control].reset_index(drop=True)
    cams = load_cameras(args.runs / "cameras" / f"{args.model}.npz")
    specs = {s.group_id: s for sc in ("clean", "blur", "distractor") for s in read_manifest(args.runs / "manifests" / f"{sc}.jsonl")}
    columns = sorted({*cols.values(), "in_matches_mean"})
    items = [(specs[g], *cameras_of(cams, g)) for g in df.group_id]
    jobs = [(args.data_root, args.model, columns, items[k : k + 8]) for k in range(0, len(items), 8)]
    with ProcessPoolExecutor(args.workers) as ex:
        out = pd.DataFrame([r for rows in ex.map(work, jobs) for r in rows])
    d = df.merge(out, on="group_id", validate="one_to_one")
    out.insert(1, "fail", d.fail)
    out.to_csv(args.out, index=False, float_format="%.6g")

    for c in columns:
        a, b = d[c].to_numpy(float), d[f"recorded:{c}"].to_numpy(float)
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-6, atol=1e-6)
        print(f"control, {c}: {int(same.sum())} of {len(d)} groups reproduce the stored score")
    parts = {"all": d, "without sfm_garden": d[d.sequence != "sfm_garden"], **{f"scenario {s}": x for s, x in d.groupby("scenario_run")}}
    print(pd.DataFrame([{"groups": n, "score": FAMILIES[f], **{v: auroc(x.fail.to_numpy(), orient(x[f"{v}:{c}"].to_numpy(), GROUP_DIRECTIONS[c]))
          for v in ("recorded", "brightened")}} for n, x in parts.items() for f, c in cols.items()]).round(3).to_string(index=False))
    print(d.groupby("sequence")[["recorded:in_matches_mean", "brightened:in_matches_mean"]].median().round(0).to_string())


if __name__ == "__main__":
    main()
