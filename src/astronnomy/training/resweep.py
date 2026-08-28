"""
Recompute the post-training augmentation sweep for runs whose LoRA weights never loaded.

Checkpoints written before the finetuned_state_dict fix stored their LoRA tensors under names
no module could claim, so every reload produced a frozen backbone carrying a classifier trained
against adapted features. The sweep those runs logged therefore describes a model that never
existed. The weights themselves are intact in the checkpoints, so the sweep can simply be redone.

Dry run (prints what would change, writes nothing):
    python -m astronnomy.training.resweep

Commit the corrected numbers over the originals in W&B:
    python -m astronnomy.training.resweep --write
"""

import argparse
import glob
import os
from datetime import datetime, timezone
from functools import partial

import torch
import wandb

from .data import get_dataloaders, prepare_data
from .train_nn import aug_val_step
from .utils import get_augment_transforms, load_checkpoint, log_metrics

# metric families the sweep writes; the tuple-valued ones are figures, which cannot live
# in a run summary and are removed rather than left stale
SCALAR_FAMILIES = ("bce_loss", "au_pr_curve", "symmetry_error", "feature_error")
FIGURE_FAMILIES = ("pr_curve", "confusion_matrix")
CORRECTED_TAG = "lora-sweep-corrected"


def collect_metrics(store):
    """A write_metrics_f that keeps the scalars instead of logging them."""

    def write(metrics, global_step):
        for name, value in metrics.items():
            if isinstance(value, tuple):  # a figure payload
                continue
            store[name] = float(value)

    return write


def sweep_one(checkpoint_path, val_dataloader, device):
    loaded = load_checkpoint(checkpoint_path, device=device)
    model, config = loaded["model"], loaded["config"]

    transforms = dict(config.data_transforms)
    for key in ("mean", "std"):
        if not torch.is_tensor(transforms.get(key)):
            transforms[key] = torch.as_tensor(transforms.get(key, 0 if key == "mean" else 1))
    augment_transforms, val_transforms = get_augment_transforms(**transforms)

    metrics = {}
    with torch.no_grad():
        aug_val_step(
            model=model,
            val_dataloader=val_dataloader,
            global_step=0,
            metrics_logger=partial(log_metrics, write_metrics_f=collect_metrics(metrics)),
            aug_prep_dict={
                key: partial(prepare_data, device=device, transform=transform)
                for key, transform in augment_transforms.items()
            },
            val_prep_f=partial(prepare_data, device=device, transform=val_transforms),
        )
    del model
    torch.cuda.empty_cache()
    return metrics


def stale_figure_keys(summary):
    return [
        key
        for key in summary.keys()
        if "/aug_" in key and key.split("/")[0] in FIGURE_FAMILIES
    ]


def main(args):
    api = wandb.Api(timeout=60)
    runs = list(api.runs(f"{args.entity}/{args.project}", per_page=200))
    if not args.all:
        runs = [r for r in runs if r.config.get("model", {}).get("use_lora")]
    if args.limit:
        runs = runs[: args.limit]
    print(f"{len(runs)} run(s) to resweep" + ("" if args.write else "  [DRY RUN - nothing is written]"))

    device = torch.device(args.device)
    loaders = {}

    for i, run in enumerate(runs, 1):
        log_dir = run.config.get("logging", {}).get("full_log_dir")
        checkpoints = sorted(glob.glob(os.path.join(log_dir or "", "*.pth")))
        if len(checkpoints) != 1:
            print(f"[{i}/{len(runs)}] {run.id}  SKIP - {len(checkpoints)} checkpoints in {log_dir}")
            continue

        if args.skip_compute:
            print(f"[{i}/{len(runs)}] {run.id}  checkpoint OK: {os.path.basename(checkpoints[0])}"
                  f"  ({os.path.basename(log_dir)[:48]}...)")
            continue

        key = (run.config["dataloader"]["dataset_root"], run.config["dataloader"]["batch_size"])
        if key not in loaders:
            loaders[key] = get_dataloaders(dataset_root=key[0], batch_size=key[1])[1]

        metrics = sweep_one(checkpoints[0], loaders[key], device)
        scalars = {k: v for k, v in metrics.items() if "/aug_" in k and k.split("/")[0] in SCALAR_FAMILIES}
        stale = stale_figure_keys(run.summary)

        sample = "au_pr_curve/aug_group=O2, crop=True"
        before, after = run.summary.get(sample), scalars.get(sample)
        delta = f"{before:.4f} -> {after:.4f}" if before is not None and after is not None else "n/a"
        print(f"[{i}/{len(runs)}] {run.id}  {len(scalars)} metrics  {sample.split('/')[1]}: {delta}")

        if args.write:
            run.summary.update(scalars)
            for stale_key in stale:
                try:
                    del run.summary[stale_key]
                except (KeyError, TypeError):
                    pass
            run.summary["aug_sweep_corrected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if CORRECTED_TAG not in run.tags:
                run.tags = list(run.tags) + [CORRECTED_TAG]
            run.update()

    if args.skip_compute:
        print("mapping check complete.")
    else:
        print("done." if args.write else "dry run complete - rerun with --write to commit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default="lveefkind")
    parser.add_argument("--project", default="DINOV3_comparison")
    parser.add_argument("--write", action="store_true", help="overwrite the aug_* values in W&B")
    parser.add_argument("--all", action="store_true", help="include non-LoRA runs (their sweep was already correct)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N runs, for a smoke test")
    parser.add_argument("--skip-compute", action="store_true",
                        help="only check that every run maps to one checkpoint (no GPU needed)")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
