"""One independent training run per LuxNix GPU container."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

import torch
from endoreg_db.utils.file_operations import ensure_directory

from lx_ai.ai_model_config.config import TrainingConfig
from lx_ai.utils.logging_utils import event


def validate_container(config: TrainingConfig, cpus: int) -> None:
    if Path(config.dataset_uuid).name != config.dataset_uuid or config.dataset_uuid in (
        "",
        ".",
        "..",
    ):
        raise ValueError("Invalid dataset identifier")
    if not config.reviewed_only or config.treat_unlabeled_as_negative:
        raise ValueError("Require reviewed labels and masked unknowns")
    if config.device != "cuda" or torch.cuda.device_count() != 1:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", required=True, type=int)
    args = parser.parse_args()
    run = uuid4().hex
    phase = "startup"
    event("training.started", run=run)
    try:
        # Legacy interactive tables include paths and per-video identifiers.
        with redirect_stdout(None):
            from lx_ai.run_training import main as run_training
            from lx_ai.ai_model_training.trainer_gastronet_multilabel import (
                train_gastronet_multilabel,
            )

            def train(config: TrainingConfig):
                nonlocal phase
                phase = "admission"
                validate_container(config, args.cpus)
                if (
                    config.runs_dir != Path("/outputs")
                    or config.training_root != Path("/inputs")
                    or (
                        config.backbone_checkpoint
                        and not config.backbone_checkpoint.is_relative_to(
                            "/inputs/checkpoints"
                        )
                    )
                ):
                    raise ValueError("Use the designated input and output mounts")
                output = ensure_directory(Path(config.runs_dir) / run, dir_mode=0o700)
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
            reason=str(exc)
            if phase == "admission" and type(exc) is ValueError
            else None,
        )
        raise SystemExit(1) from None
    event("training.completed", run=run)


if __name__ == "__main__":
    main()
