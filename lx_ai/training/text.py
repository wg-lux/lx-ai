"""Train a multilabel classification head on approved, frozen language model embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

import torch
from endoreg_db.utils.file_operations import atomic_write_file
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from safetensors.torch import load, save
from torch.nn.functional import binary_cross_entropy_with_logits

from lx_ai.training.container import OUTPUT_ROOT, cpu_budget
from lx_ai.utils.logging_utils import event

Code = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
Target = Annotated[int, Field(ge=0, le=1)] | None


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Record(Contract):
    record: UUID
    group: UUID
    split: Literal["train", "validation", "test", "pool"]
    source: Literal["clinician_reviewed", "unlabeled"]
    targets: list[Target] | None


class Round(Contract):
    model: Code
    dataset: Code
    round: int = Field(ge=1)
    labels: list[Code] = Field(min_length=1, max_length=512)
    embeddings_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[Record]
    epochs: int = Field(ge=1, le=10000)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0, le=1)
    selection_budget: int = Field(ge=0)
    seed: int = Field(ge=0, lt=2**32)

    @model_validator(mode="after")
    def check_membership(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Duplicate label code")
        if len({r.record for r in self.records}) != len(self.records):
            raise ValueError("Duplicate record")
        groups: dict[UUID, str] = {}
        for r in self.records:
            if groups.setdefault(r.group, r.split) != r.split:
                raise ValueError("Subject group crosses splits")
            if r.split == "pool":
                if r.targets is not None or r.source != "unlabeled":
                    raise ValueError("Pool must be unlabeled")
            elif (
                r.source != "clinician_reviewed"
                or not r.targets
                or len(r.targets) != len(self.labels)
                or all(v is None for v in r.targets)
            ):
                raise ValueError("Expected reviewed labels in label order")
        if not {"train", "validation"}.issubset(groups.values()):
            raise ValueError("Training and validation splits are required")
        return self

    def holdout_id(self) -> str | None:
        # Immutable record revisions and fixed truth only. The training pool can grow.
        rows = sorted(
            (r.record.hex, r.group.hex, r.targets)
            for r in self.records
            if r.split == "test"
        )
        if not rows:
            return None
        payload = json.dumps([self.dataset, self.labels, rows], separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class Rates(Contract):
    precision: float | None
    recall: float | None
    f1: float | None


class LabelRates(Rates):
    support: int


class Scores(Rates):
    tp: int
    fp: int
    fn: int
    tn: int
    perLabel: list[LabelRates]


class History(Contract):
    trainLoss: list[float] = Field(default_factory=list)
    valLoss: list[float] = Field(default_factory=list)


class Summary(Contract):
    schemaVersion: Literal[1] = 1
    modality: Literal["text"] = "text"
    runId: Code
    model: Code
    dataset: Code
    round: int
    labels: list[Code]
    holdoutId: str | None
    trainingCount: int
    validationCount: int
    testCount: int
    selectedCount: int
    history: History
    validation: Scores
    test: Scores | None


class ReviewQueue(Contract):
    status: Literal["pending_human_review"] = "pending_human_review"
    records: list[UUID]


def _rates(tp: int, fp: int, fn: int) -> Rates:
    return Rates(
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    )


def _scores(logits: torch.Tensor, truth: torch.Tensor) -> Scores:
    # A missing judgment (-1) contributes to neither side of the confusion matrix.
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite prediction")
    pos, neg = logits >= 0, logits < 0
    yes, no = truth == 1, truth == 0
    counts = torch.stack((pos & yes, pos & no, neg & yes, neg & no), dim=-1).sum(dim=0)
    labels = [
        LabelRates(support=tp + fn, **_rates(tp, fp, fn).model_dump())
        for tp, fp, fn, _ in counts.tolist()
    ]
    tp, fp, fn, tn = counts.sum(dim=0).tolist()
    return Scores(
        tp=tp, fp=fp, fn=fn, tn=tn, perLabel=labels, **_rates(tp, fp, fn).model_dump()
    )


def _loss(logits: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    known = truth >= 0
    loss = binary_cross_entropy_with_logits(
        logits[known], truth[known], reduction="sum"
    )
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    return loss


def train(snapshot: Path, output: Path, run: str) -> Summary:
    TypeAdapter(Code).validate_python(run)
    destination = output / run
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Run directory already exists")
    manifest = (snapshot / "round.json").read_bytes()
    cfg = Round.model_validate_json(manifest)
    blob = (snapshot / "embeddings.safetensors").read_bytes()
    if hashlib.sha256(blob).hexdigest() != cfg.embeddings_sha256:
        raise ValueError("Embedding snapshot mismatch")
    tensors = load(blob)
    del blob
    x = tensors["embeddings"]
    if (
        len(tensors) != 1
        or x.ndim != 2
        or x.dtype != torch.float32
        or x.shape[0] != len(cfg.records)
        or not x.shape[1]
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid embedding matrix")
    y = torch.full((len(cfg.records), len(cfg.labels)), -1.0)
    splits: dict[str, list[int]] = {
        k: [] for k in ("train", "validation", "test", "pool")
    }
    for i, record in enumerate(cfg.records):
        splits[record.split].append(i)
        if record.targets is not None:
            y[i] = torch.tensor([v if v is not None else -1 for v in record.targets])
    training = torch.tensor(splits["train"])
    validation, test, pool = splits["validation"], splits["test"], splits["pool"]
    if not all((y[training] == bit).any(dim=0).all() for bit in (0, 1)):
        raise ValueError("Each label needs positive and negative training evidence")
    train_count = int((y[training] >= 0).sum())
    val_count = int((y[validation] >= 0).sum())

    torch.manual_seed(cfg.seed)
    head = torch.nn.Linear(x.shape[1], len(cfg.labels))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.learning_rate)
    history = History()
    state: dict[str, torch.Tensor] = {}
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        total = 0.0
        for batch in training[torch.randperm(len(training))].split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(head(x[batch]), y[batch])
            total += loss.item()
            (loss / (y[batch] >= 0).sum()).backward()
            optimizer.step()
        with torch.no_grad():
            val = _loss(head(x[validation]), y[validation]).item() / val_count
            if val < best:
                best = val
                best_epoch = epoch
                state = {k: v.clone() for k, v in head.state_dict().items()}
        history.trainLoss.append(total / train_count)
        history.valLoss.append(val)
        event(
            "training.epoch",
            run=run,
            epoch=epoch,
            train_loss=total / train_count,
            val_loss=val,
        )

    head.load_state_dict(state)
    with torch.inference_mode():
        validation_scores = _scores(head(x[validation]), y[validation])
        test_scores = _scores(head(x[test]), y[test]) if test else None
        selected: list[UUID] = []
        if pool and cfg.selection_budget:
            probs = head(x[pool]).sigmoid()
            if not torch.isfinite(probs).all():
                raise ValueError("Non-finite pool predictions")
            margin = (probs - 0.5).abs().mean(dim=1)
            order = margin.argsort(stable=True)[: cfg.selection_budget].tolist()
            selected = [cfg.records[pool[i]].record for i in order]
    summary = Summary(
        runId=run,
        model=cfg.model,
        dataset=cfg.dataset,
        round=cfg.round,
        labels=cfg.labels,
        holdoutId=cfg.holdout_id(),
        trainingCount=len(training),
        validationCount=len(validation),
        testCount=len(test),
        selectedCount=len(selected),
        history=history,
        validation=validation_scores,
        test=test_scores,
    )
    weights = save(
        state,
        metadata={
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "model": cfg.model,
            "labels": json.dumps(cfg.labels),
            "epoch": str(best_epoch),
        },
    )
    queue = ReviewQueue(records=selected)
    # The aggregate is the completion marker. Never publish it after an artifact failure.
    for name, content in (
        ("head.safetensors", weights),
        ("review-queue.json", queue.model_dump_json().encode()),
        ("training-summary.json", summary.model_dump_json().encode()),
    ):
        atomic_write_file(
            destination=destination / name,
            content=[content],
            file_mode=0o600,
            dir_mode=0o700,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int)
    args = parser.parse_args()
    run = uuid4().hex
    try:
        snapshot = Path("/inputs/text")
        if (
            not OUTPUT_ROOT.is_dir()
            or OUTPUT_ROOT.is_symlink()
            or snapshot.resolve() != snapshot
        ):
            raise ValueError("Invalid text training mounts")
        for name in ("round.json", "embeddings.safetensors"):
            path = snapshot / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Expected regular files on the approved snapshot")
        torch.set_num_threads(cpu_budget(args.cpus))
        train(snapshot, OUTPUT_ROOT, run)
    except Exception as exc:
        event("training.failed", run=run, error=type(exc).__name__)
        raise SystemExit(1) from None
    event("training.completed", run=run)
