"""Run a geometry model on every group of a manifest and cache the predictions.

Writes ``<out>/<group_id>.npz`` (see ``va4mr.models.Prediction``) and ``<out>/run.json``.
Needs the ``[model]`` extra and, for VGGT, a CUDA GPU in practice.

Example (on the GPU box):
    python scripts/run_inference.py --manifest outputs/manifests/clean_dev.jsonl \
        --model vggt --out outputs/preds/vggt_clean_dev
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.models import build_model
from va4mr.provenance import git_state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3", "oracle"])
    ap.add_argument("--checkpoint", default=None,
                    help="model checkpoint (defaults: facebook/VGGT-1B for vggt, yyfz233/Pi3 for pi3)")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--undistort", action="store_true",
                    help="undistort fr1/fr2 images (calibrated K) instead of raw images with the ROS default K")
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-precision-maps", action="store_true", help="store maps as float32 instead of float16")
    ap.add_argument("--overwrite", action="store_true", help="recompute groups that already have a prediction")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = read_manifest(args.manifest)
    todo = [s for s in specs if args.overwrite or not (out / f"{s.group_id}.npz").exists()]
    print(f"{len(specs)} groups in manifest, {len(todo)} to run")

    kwargs = {"checkpoint": args.checkpoint} if args.checkpoint else {}
    t_load = time.perf_counter()
    model = build_model(args.model, **kwargs)
    t_load = time.perf_counter() - t_load

    seqs = SequenceCache(args.data_root, undistort=args.undistort)
    runtimes = []
    t_start = time.perf_counter()
    for spec in tqdm(todo, desc=args.model):
        pred = model.predict(load_group(spec, seqs))
        pred.save(out / f"{spec.group_id}.npz", half=not args.full_precision_maps)
        if "runtime_s" in pred.extras:
            runtimes.append(pred.extras["runtime_s"])

    info = {
        "model": args.model,
        "checkpoint": getattr(model, "checkpoint", None),
        "manifest": str(args.manifest),
        "undistort": args.undistort,
        "n_groups_manifest": len(specs),
        "n_groups_run": len(todo),
        "model_load_s": t_load,
        "total_s": time.perf_counter() - t_start,
        "forward_s_median": float(np.median(runtimes)) if runtimes else None,
        "host": platform.node(),
        "repo": git_state(),
    }
    if args.model == "pi3":  # a clone on the Python path (scripts/vast_setup.sh): ask git for its commit
        try:
            import subprocess

            import pi3

            root = Path(list(pi3.__path__)[0]).parent
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
            info["pi3_commit"] = commit.stdout.strip() or None
        except Exception:
            pass
    if args.model == "vggt":  # installed from git: the commit is in the install metadata
        try:
            from importlib.metadata import distribution

            direct_url = json.loads(distribution("vggt").read_text("direct_url.json") or "{}")
            info["vggt_commit"] = direct_url.get("vcs_info", {}).get("commit_id")
        except Exception:
            pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except ImportError:
        pass
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
