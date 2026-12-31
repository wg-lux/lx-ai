"""Small, synthetic frozen-encoder rounds with no network or clinical data."""

import hashlib
import json
from uuid import uuid4

import pytest
import torch
from endoreg_db.utils.file_operations import atomic_write_file
from pydantic import ValidationError
from safetensors import safe_open
from safetensors.torch import load, save

from lx_ai.training import text


@pytest.fixture
def manifest():
    rows = [
        ("train", [1, 0]),
        ("train", [0, 1]),
        ("validation", [1, None]),
        ("test", [1, 0]),
        ("pool", None),
        ("pool", None),
    ]
    return dict(
        dataset="cohort-A",
        model="frozen-v1",
        labels=["alpha", "beta"],
        round=2,
        epochs=2,
        selection_budget=1,
        batch_size=2,
        seed=3,
        learning_rate=0.1,
        records=[
            dict(
                record=str(uuid4()),
                group=str(uuid4()),
                split=split,
                source="clinician_reviewed" if targets else "unlabeled",
                targets=targets,
            )
            for split, targets in rows
        ],
    )


def snapshot(path, manifest, vectors=None):
    if vectors is None:
        vectors = torch.tensor([[1.0, 0], [0, 1], [1, 0], [1, 0], [0, 0], [5, 6]])
    blob = save({"embeddings": vectors})
    manifest["embeddings_sha256"] = hashlib.sha256(blob).hexdigest()
    for name, content in (
        ("round.json", json.dumps(manifest).encode()),
        ("embeddings.safetensors", blob),
    ):
        atomic_write_file(destination=path / name, content=[content])
    return path


def test_reproducible_training_and_blind_holdout(manifest, tmp_path):
    data = snapshot(tmp_path / "input", manifest)
    first = text.train(data, tmp_path, "first")
    with pytest.raises(FileExistsError):
        text.train(data, tmp_path, "first")
    run = tmp_path / "first"
    payload = (run / "training-summary.json").read_text()
    assert first == text.Summary.model_validate_json(payload)
    assert first.trainingCount == 2 and first.selectedCount == 1
    assert first.testCount == first.validationCount == 1
    assert first.validation.perLabel[1].support == 0
    assert first.validation.perLabel[1].precision is None
    assert first.test and first.holdoutId
    assert len(first.history.trainLoss) == len(first.history.valLoss) == 2
    for row in manifest["records"]:
        assert row["record"] not in payload and row["group"] not in payload
    queue = json.loads((run / "review-queue.json").read_text())
    assert queue["status"] == "pending_human_review"
    assert len(queue["records"]) == 1
    assert queue["records"][0] in {r["record"] for r in manifest["records"][4:]}
    for path in run.iterdir():
        assert path.stat().st_mode & 0o777 == 0o600
    with safe_open(run / "head.safetensors", framework="pt") as f:
        loss = first.history.valLoss
        assert int(f.metadata()["epoch"]) == loss.index(min(loss)) + 1
    manifest["records"][3]["targets"] = [0, 1]
    second = text.train(snapshot(data, manifest), tmp_path, "second")
    assert first.history == second.history
    assert first.holdoutId != second.holdoutId
    weights = load((run / "head.safetensors").read_bytes())
    changed = load((tmp_path / "second/head.safetensors").read_bytes())
    for key in ("weight", "bias"):
        torch.testing.assert_close(weights[key], changed[key])


def test_no_holdout_or_pool(manifest, tmp_path):
    manifest["records"] = manifest["records"][:3]
    data = snapshot(tmp_path / "input", manifest, torch.ones((3, 2)))
    summary = text.train(data, tmp_path, "run")
    assert summary.test is summary.holdoutId is None
    assert summary.selectedCount == summary.testCount == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(labels=["dup", "dup"]),
        lambda m: m.update(model="private/path"),
        lambda m: m["records"][0].update(source="unlabeled"),
        lambda m: m["records"][2].update(targets=[None, None]),
        lambda m: m["records"][3].update(targets=[True, False]),
        lambda m: m["records"][4].update(targets=[0, 1]),
        lambda m: m["records"][4].update(group=m["records"][3]["group"]),
        lambda m: m["records"][0].update(record=m["records"][1]["record"]),
    ],
)
def test_refuse_untrusted_inputs(change, manifest, tmp_path):
    change(manifest)
    with pytest.raises(ValidationError):
        text.train(snapshot(tmp_path / "input", manifest), tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_refuse_tamper_and_invalid_embeddings(manifest, tmp_path):
    data = snapshot(tmp_path / "input", manifest, torch.full((6, 2), float("nan")))
    with pytest.raises(ValueError, match="embedding matrix"):
        text.train(data, tmp_path, "refused")
    atomic_write_file(destination=data / "embeddings.safetensors", content=[b"altered"])
    with pytest.raises(ValueError, match="snapshot mismatch"):
        text.train(data, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_exact_metrics_with_unknowns():
    scores = text._scores(
        torch.tensor([[0, -1, 1], [1, 1, -1]]), torch.tensor([[1, 1, -1], [0, 1, 0]])
    )
    assert (scores.tp, scores.fp, scores.fn, scores.tn) == (2, 1, 1, 1)
    assert scores.f1 == scores.precision == scores.recall == 2 / 3
    assert scores.perLabel[0].precision == 0.5
    assert scores.perLabel[2].f1 is None


def test_failed_artifact_prevents_completion(manifest, tmp_path, monkeypatch):
    def fail(**kwargs):
        raise OSError("no space")

    monkeypatch.setattr(text, "atomic_write_file", fail)
    with pytest.raises(OSError):
        text.train(snapshot(tmp_path / "input", manifest), tmp_path, "failed")
    assert not (tmp_path / "failed/training-summary.json").exists()
