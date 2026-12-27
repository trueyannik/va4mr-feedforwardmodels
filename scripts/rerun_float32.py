"""Rerun VGGT on fr1_desk in float32 and compare with the main run (RTX 4090, bf16).

Same images, perturbations, metrics and scores as the main run. Only the hardware and the
number format differ. The committed comparison was computed on an Apple M2 Pro (MPS), and its
predictions are the ones drawn in the failure-case figures of the report.

    python scripts/rerun_float32.py --groups examples   # the 4 groups of the figures, a few minutes
    python scripts/rerun_float32.py                     # all 131 fr1_desk groups, 25 minutes, 3 GB on disk

Writes the predictions to ``--preds`` and ``comparison_<groups>.csv`` to ``--out``. Existing
predictions are reused when it is run again.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.evaluation import evaluate_group
from va4mr.models.base import Prediction
from va4mr.scores import compute_scores

EXAMPLES = [
    "fr1_desk_clean_s10_00400__distr_unrelated_first",  # hidden failure: cameras wrong, depth normal
    "fr1_desk_clean_s10_00400__distr_clean",  # the same 8 images without the distractor
    "fr1_desk_clean_s10_00200__blur_all_50",  # blur failure
    "fr1_desk_overlap_s5_00210",  # failure that the scores miss
]
SCENARIOS = ["clean", "overlap", "isolated", "blur", "distractor"]
COLUMNS = ["auc30", "rre_mean", "rte_median", "abs_rel_group", "epi_inlier_1px"]
FAIL_AUC = 0.7  # same definition as WP4


def main_run() -> pd.DataFrame:
    """Errors and scores of the main run, one row per group."""
    tables = []
    for sc in SCENARIOS:
        run = Path(f"results/wp3/vggt_{sc}")
        scores = pd.read_csv(run / "scores_groups.csv")[["group_id", "epi_inlier_1px"]]
        tables.append(pd.read_csv(run / "groups.csv").merge(scores, on="group_id").assign(scenario=sc))
    return pd.concat(tables).set_index("group_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", choices=["examples", "fr1_desk"], default="fr1_desk")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--preds", type=Path, default=Path("outputs/preds/float32_fr1_desk"))
    ap.add_argument("--out", type=Path, default=Path("results/float32_rerun"))
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the first one available)")
    args = ap.parse_args()

    specs = {s.group_id: s for f in sorted(Path("results/manifests").glob("*.jsonl")) for s in read_manifest(f)}
    wanted = EXAMPLES if args.groups == "examples" else [g for g, s in specs.items() if s.sequence == "fr1_desk"]
    args.preds.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [g for g in wanted if not (args.preds / f"{g}.npz").exists()]
    print(f"{len(wanted)} groups, {len(todo)} still to run")

    seqs = SequenceCache(args.data_root)
    model = None
    if todo:
        import torch

        from va4mr.models.vggt_model import VGGTModel

        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"loading VGGT on {device} (downloads about 5 GB the first time) ...")
        model = VGGTModel(device=device, dtype=torch.float32)

    rows = []
    for k, name in enumerate(wanted, 1):
        start = time.perf_counter()
        group = load_group(specs[name], seqs)
        file = args.preds / f"{name}.npz"
        if file.exists():
            pred = Prediction.load(file)
        else:
            pred = model.predict(group)
            partial = file.with_name("partial.npz")
            pred.save(partial)
            partial.replace(file)  # an interrupted run never leaves a broken file under the final name
        errors, _ = evaluate_group(pred, group)
        scores, _ = compute_scores(pred, group.images)
        rows.append({"group_id": name, **{c: {**errors, **scores}[c] for c in COLUMNS}})
        print(f"[{k}/{len(wanted)}] {name}: AUC@30 {errors['auc30']:.3f} ({time.perf_counter() - start:.0f} s)", flush=True)

    new = pd.DataFrame(rows).set_index("group_id")
    reference = main_run().loc[new.index]
    table = pd.DataFrame({"scenario": reference.scenario})
    for c in COLUMNS:
        table[f"{c}_main"], table[f"{c}_float32"] = reference[c], new[c]
    table["fail_main"], table["fail_float32"] = reference.auc30 < FAIL_AUC, new.auc30 < FAIL_AUC
    table.to_csv(args.out / f"comparison_{args.groups}.csv", float_format="%.4f")

    print(f"\nfloat32 against the main run (bf16), {len(table)} groups: absolute difference per group")
    print((new[COLUMNS] - reference[COLUMNS]).abs().agg(["median", "max"]).round(4).to_string())
    same = table.fail_main == table.fail_float32
    print(f"same label (failed or not): {int(same.sum())} of {len(table)}")
    print(f"wrote {args.out}/comparison_{args.groups}.csv")


if __name__ == "__main__":
    main()
