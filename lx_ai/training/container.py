"""Run one approved training job within its CPU and device allocation."""

from __future__ import annotations

import argparse
import os
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

import torch
from endoreg_db.utils.file_operations import ensure_directory

from lx_ai.ai_model_config.config import TrainingConfig
from lx_ai.utils.logging_utils import event


OUTPUT_ROOT = Path("/outputs")


def cpu_budget(
    requested: int | None, quota: Path = Path("/sys/fs/cgroup/cpu.max")
) -> int:
    """Bound local and scheduled training by CPU affinity and the cgroup v2 quota."""
    available = len(os.sched_getaffinity(0))
    try:
        raw = quota.read_text()
    except FileNotFoundError:
        # Hosts without a cgroup v2 CPU controller still enforce affinity.
        pass
    else:
        limit, period = raw.split()
        period_us = int(period)
        if period_us <= 0 or (limit != "max" and int(limit) <= 0):
            raise ValueError("Invalid CPU quota")
        if limit != "max":
            available = min(available, max(1, int(limit) // period_us))
    if requested is not None:
        if requested < 1:
            raise ValueError("CPU allocation must be positive")
        available = min(available, requested)
    return available


def validate_container(config: TrainingConfig, cpus: int, device: str = "cuda") -> None:
    if Path(config.dataset_uuid).name != config.dataset_uuid or config.dataset_uuid in (
        "",
        ".",
        "..",
    ):
        raise ValueError("Invalid dataset identifier")
    if not config.reviewed_only or config.treat_unlabeled_as_negative:
        raise ValueError("Require reviewed labels and masked unknowns")
    if device not in {"cpu", "cuda"} or config.device != device:
        raise ValueError("The training device must match the approved profile")
    if device == "cpu":
        if config.bf16:
            raise ValueError("Local CPU training requires device cpu and FP32")
    elif torch.cuda.device_count() != 1:
        raise ValueError("Require device cuda and exactly one visible GPU")
    if not config.frozen_registry or config.save_bucket_snapshot:
        raise ValueError("Require frozen_registry and disable bucket snapshot writes")
    if config.data_source != "postgres" or config.frame_materialization.enabled:
        raise ValueError("Require PostgreSQL and pre-provisioned frames")
    if config.backbone_name == "gastro_rn50" and config.backbone_checkpoint is None:
        raise ValueError("Require a pinned GastroNet checkpoint")
    if config.backbone_name.endswith("_imagenet"):
        raise ValueError("Container training requires an offline backbone")
    if config.loader_workers > cpus - 1:
        raise ValueError("Reserve one CPU for training in addition to loader workers")


def validate_mounts(config: TrainingConfig) -> None:
    if config.runs_dir != OUTPUT_ROOT or config.training_root != Path("/inputs"):
        raise ValueError("Use the designated input and output mounts")
    if (
        config.backbone_checkpoint
        and not config.backbone_checkpoint.resolve().is_relative_to(
            "/inputs/checkpoints"
        )
    ):
        raise ValueError("Use a checkpoint from the approved mount")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpus", type=int, help="CPU ceiling (default: available allocation)"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run = uuid4().hex
    phase = "startup"
    event("training.started", run=run)
    try:
        # Legacy interactive tables include paths and per-video identifiers.
        with redirect_stdout(None):
            from lx_ai.run_training import main as run_training
            from lx_ai.ai_model_training.trainer_gastronet_multilabel import (
                TrainResult,
                train_gastronet_multilabel,
            )

            def train(config: TrainingConfig) -> TrainResult:
                nonlocal phase
                phase = "admission"
                cpus = cpu_budget(args.cpus)
                validate_container(config, cpus, args.device)
                validate_mounts(config)
                threads = cpus - config.loader_workers
                torch.set_num_threads(threads)
                event(
                    "training.resources",
                    run=run,
                    device=args.device,
                    threads=threads,
                    workers=config.loader_workers,
                )
                output = ensure_directory(OUTPUT_ROOT / run, dir_mode=0o700)
                phase = "training"
                return train_gastronet_multilabel(
                    config.model_copy(update={"runs_dir": output}), run_id=run
                )

            run_training(train_fn=train)
    except Exception as exc:
        event(
            "training.failed",
            run=run,
            phase=phase,
            error=type(exc).__name__,
        )
        raise SystemExit(1) from None
    event("training.completed", run=run)


if __name__ == "__main__":
    main()
