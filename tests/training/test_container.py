"""Small synthetic training runs. No network, clinical data or pretrained weights."""

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from endoreg_db.utils.file_operations import atomic_write_file
from PIL import Image

from lx_ai.ai_model.losses import TrainingFocalLoss, focal_loss_with_mask
from lx_ai.ai_model.model_backbones import MultiLabelBackboneHead
from lx_ai.ai_model_config.config import TrainingConfig
from lx_ai.ai_model_split.video_bucket_allocator import (
    assign_buckets_with_persistent_video_registry,
)
from lx_ai.ai_model_split.video_bucket_registry import VideoBucketRegistry
from lx_ai.ai_model_training import trainer_gastronet_multilabel as trainer
from lx_ai.training.container import cpu_budget, validate_container, validate_mounts
from tests.ai_model_config.test_training_config import _base_config_dict


@pytest.fixture
def config(tmp_path):
    return TrainingConfig.model_validate(
        dict(
            _base_config_dict(tmp_path),
            backbone_name="resnet50_random",
            backbone_checkpoint=None,
            frozen_registry=True,
            reviewed_only=True,
            save_bucket_snapshot=False,
            loader_workers=0,
            log_interval=1,
            batch_size=2,
            num_epochs=2,
            use_scheduler=False,
        )
    )


def test_weights_and_mask_gradient():
    targets = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    masks = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    logits = torch.randn(2, 2, requires_grad=True)
    weights = torch.tensor([0.9, 1.1])
    expected = focal_loss_with_mask(logits, targets, masks, weights)
    actual = TrainingFocalLoss(weights, alpha=0.25, gamma=2.0)(logits, targets, masks)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_registry_read_only(config, monkeypatch):
    inputs = dict(
        config=config,
        video_ids=[11, 12],
        dataset_ids_per_frame=[1, 1],
        label_vectors=[[1], [0]],
        label_masks=[[1], [1]],
        label_names=["label"],
    )
    allocate = assign_buckets_with_persistent_video_registry
    with pytest.raises(ValueError, match="Frozen"):
        allocate(**inputs)
    registry = VideoBucketRegistry(
        config.training_root / "bucket_registry/video_bucket_registry.json", 5
    )
    registry.set("video:11", 0)
    registry.set("video:12", 4)
    registry.save()
    monkeypatch.setattr(
        VideoBucketRegistry, "save", lambda self: pytest.fail("registry write")
    )
    assert allocate(**inputs)["test_indices"] == [1]


def test_container_policy(config, monkeypatch):
    config.device = "cuda"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    validate_container(config, 1)
    for changes in (
        {"loader_workers": 1},
        {"frozen_registry": False},
        {"device": "cpu"},
        {"save_bucket_snapshot": True},
        {"reviewed_only": False},
        {"treat_unlabeled_as_negative": True},
        {"dataset_uuid": "../../outside"},
    ):
        with pytest.raises(ValueError):
            validate_container(config.model_copy(update=changes), 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="one visible"):
        validate_container(config, 2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_epoch(config, device, monkeypatch, tmp_path, capsys):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config.device = device
    config.bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    config.loader_workers = 1 if device == "cpu" else 0
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (90, 110, 120)).save(buf, format="PNG")
    frame = atomic_write_file(
        destination=tmp_path / "synthetic.png", content=[buf.getvalue()]
    )
    data = dict(
        image_paths=[str(frame)] * 7,
        frame_ids=list(range(7)),
        label_vectors=[[1, 0], [0, 1], [None, 0], [0, None], [1, 0], [1, 0], [0, 1]],
        label_masks=[[1, 1], [1, 1], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]],
        labels=[{"id": 11, "name": "polyp"}, {"id": 12, "name": "blood"}],
        labelset={"version": 3},
        train_indices=[0, 1, 2, 3],
        val_indices=[4, 5],
        test_indices=[6],
    )
    if device == "cpu":
        data["label_vectors"][4:6] = [[1, None], [1, None]]
        data["label_masks"][4:6] = [[1, 0], [1, 0]]
    monkeypatch.setattr(trainer, "build_dataset_for_training", lambda **kw: data)
    monkeypatch.setattr(
        trainer,
        "create_multilabel_model",
        lambda **kw: MultiLabelBackboneHead(
            torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1)), 3, 2
        ),
    )
    original = trainer.compute_class_weights

    def train_only(y, m):
        assert len(y) == 4
        return original(y, m)

    monkeypatch.setattr(trainer, "compute_class_weights", train_only)
    result = trainer.train_gastronet_multilabel(config, run_id="synthetic")
    events = [
        json.loads(line)
        for line in capsys.readouterr().err.splitlines()
        if line.startswith('{"event":')
    ]
    assert [row["event"] for row in events].count("training.epoch") == 2
    assert all(
        str(tmp_path) not in str(row) and "polyp" not in str(row) for row in events
    )
    progress = [row for row in events if row["event"] == "training.progress"]
    assert len(progress) == 4 and progress[-1]["samples"] == 4
    assert progress[-1]["samples_per_second"] > 0
    meta = json.loads(Path(result["meta_path"]).read_text())
    assert meta["run_id"] == "synthetic" and len(meta["history"]["val_loss"]) == 2
    assert meta["history"]["test_loss"] is not None
    assert meta["selection"]["metric"] == ("val_f1" if device == "cuda" else "val_loss")
    assert events[-1]["event"] == "training.saved"
    assert "classifier.weight" in torch.load(
        result["model_path"], weights_only=True, map_location="cpu"
    )


@pytest.mark.skipif(not shutil.which("nix-instantiate"), reason="Nix unavailable")
def test_luxnix_job():
    job = Path(__file__).resolve().parents[2] / "cluster/job.nix"
    args = dict(
        image="test@sha256:" + "a" * 64,
        namespace="test",
        runtimeConfig="runtime",
        trainingConfig="training",
        credentials="secret",
        inputs="inputs",
        outputs="outputs",
    )

    def render():
        return subprocess.run(
            [
                "nix-instantiate",
                "--eval",
                "--strict",
                "--json",
                "--expr",
                f"import {job} (builtins.fromJSON ''{json.dumps(args)}'')",
            ],
            capture_output=True,
            text=True,
        )

    rendered = render()
    assert rendered.returncode == 0, rendered.stderr
    spec = json.loads(rendered.stdout)["spec"]
    pod = spec["template"]["spec"]
    (worker,) = pod["containers"]
    assert pod["nodeSelector"]["luxnix.org/training"] == "dedicated"
    assert spec["backoffLimit"] == 0 and pod["restartPolicy"] == "Never"
    assert worker["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert worker["args"] == ["--cpus", "1"]
    assert next(m for m in worker["volumeMounts"] if m["name"] == "inputs")["readOnly"]
    args["image"] = "test:latest"
    assert render().returncode != 0


def test_container_entrypoint(config, monkeypatch, tmp_path, capsys):
    import sys

    from lx_ai import run_training
    from lx_ai.training import container

    monkeypatch.setattr(sys, "argv", ["trainer", "--cpus", "1"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    mounted = config.model_copy(
        update={
            "device": "cuda",
            "training_root": Path("/inputs"),
            "runs_dir": Path("/outputs"),
        }
    )
    monkeypatch.setattr(run_training, "main", lambda train_fn: train_fn(mounted))
    monkeypatch.setattr(
        container, "ensure_directory", lambda path, **kw: tmp_path / path.name
    )
    runs = []
    threads = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)

    def record(cfg, run_id):
        assert cfg.runs_dir == tmp_path / run_id
        runs.append(run_id)
        print("private diagnostic")

    monkeypatch.setattr(trainer, "train_gastronet_multilabel", record)
    container.main()
    container.main()
    assert len(set(runs)) == 2
    assert threads == [1, 1]
    mounted.reviewed_only = False
    with pytest.raises(SystemExit, match="1"):
        container.main()
    captured = capsys.readouterr()
    assert "private diagnostic" not in captured.out + captured.err
    events = [
        json.loads(line)
        for line in captured.err.splitlines()
        if line.startswith('{"event":')
    ]
    assert [
        row["run"] for row in events if row["event"] == "training.completed"
    ] == runs
    assert (
        events[-1]["event"] == "training.failed" and events[-1]["phase"] == "admission"
    )


def test_reviewed_selection(config, monkeypatch):
    from unittest.mock import MagicMock

    from endoreg_db.models import AIDataSet
    from endoreg_db.services.datasets import training_selection
    from endoreg_db.services.datasets.training_manifests import approved_video_filter

    from lx_ai import run_training  # noqa: F401
    from lx_ai.integrations.endoreg_db.database.django_repository import (
        DjangoORMRepository,
    )

    dataset = AIDataSet(
        pk=1,
        dataset_type=AIDataSet.DATASET_TYPE_IMAGE,
        ai_model_type=AIDataSet.AI_MODEL_TYPE_IMAGE_MULTILABEL,
    )
    lookup = MagicMock()
    lookup.return_value.first.return_value = dataset
    monkeypatch.setattr(AIDataSet.objects, "filter", lookup)
    frames = MagicMock()
    select = MagicMock(return_value=(frames, None))
    monkeypatch.setattr(training_selection, "training_annotation_querysets", select)
    assert DjangoORMRepository().get_annotations(1, reviewed_only=True) == []
    select.assert_called_once_with(dataset, source_scope="frame_only")
    frames.filter.assert_called_once_with(
        approved_video_filter("frame__video__"),
        value__isnull=False,
        model_meta_id__isnull=True,
        annotator__isnull=False,
    )
    frames.filter.return_value.exclude.assert_called_once_with(annotator="")


def test_reviewed_input_scope(config, monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from lx_ai.utils import data_loader_for_model_input as loader

    repository = MagicMock()
    monkeypatch.setattr(loader, "get_database_repository", lambda: repository)
    config.dataset_ids = [1]
    repository.get_annotations.return_value = []
    with pytest.raises(ValueError, match="No approved"):
        loader.build_dataset_for_training(config=config)
    repository.get_annotations.assert_called_once_with(1, reviewed_only=True)
    label = {"id": 1, "name": "polyp"}
    repository.get_labelset.return_value = {"id": 5, "version": 3, "labels": [label]}
    frame = {
        "id": 1,
        "video_id": 11,
        "file_path": str(tmp_path),
        "relative_path": "outside.png",
    }
    repository.get_annotations.return_value = [
        {
            "frame": frame,
            "label": label,
            "value": True,
            "annotator": "synthetic",
            "dataset_id": 1,
        }
    ]
    atomic_write_file(destination=tmp_path / "outside.png", content=[b"synthetic"])
    with pytest.raises(ValueError, match="approved input mount"):
        loader.build_dataset_for_training(config=config)


def test_cpu_profile(config, monkeypatch, tmp_path):
    quota = tmp_path / "cpu.max"
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(8)))
    assert cpu_budget(None, quota) == 8
    atomic_write_file(destination=quota, content=[b"350000 100000"])
    assert cpu_budget(None, quota) == 3
    assert cpu_budget(2, quota) == 2
    with pytest.raises(ValueError):
        cpu_budget(0, quota)
    atomic_write_file(destination=quota, content=[b"max 100000"])
    assert cpu_budget(12, quota) == 8
    atomic_write_file(destination=quota, content=[b"max 0"])
    with pytest.raises(ValueError, match="quota"):
        cpu_budget(None, quota)
    config.device = "cpu"
    validate_container(config, 3, "cpu")
    with pytest.raises(ValueError):
        validate_container(config.model_copy(update={"bf16": True}), 3, "cpu")
    with pytest.raises(ValueError):
        validate_container(config.model_copy(update={"loader_workers": 3}), 3, "cpu")


@pytest.mark.skipif(not shutil.which("nix-instantiate"), reason="Nix unavailable")
@pytest.mark.parametrize(
    "target,node", [("local", "local-node"), ("remote", "gpu-node")]
)
def test_deploy(target, node):
    module = Path(__file__).resolve().parents[2] / "cluster/deploy.nix"
    args = dict(
        target=target,
        job=dict(
            image="test@sha256:" + "a" * 64,
            namespace="training",
            runtimeConfig="runtime",
            trainingConfig="training",
            credentials="secret",
            inputs="inputs",
            outputs="outputs",
            cpus=6,
        ),
        api=dict(
            centerId=9, jobId="cbed4396-b77c-42d7-ad6f-8148d0600b2b", socketGroup="web"
        ),
        kubeconfigFile="/run/credentials/training",
    )
    if target == "remote":
        args["remoteNode"] = node

    def render():
        expr = f"""import {module} (builtins.fromJSON ''{json.dumps(args)}'') {{ config.networking.hostName = "local-node"; }}"""
        return subprocess.run(
            ["nix-instantiate", "--eval", "--strict", "--json", "--expr", expr],
            capture_output=True,
            text=True,
        )

    result = render()
    assert result.returncode == 0, result.stderr
    cluster = json.loads(result.stdout)["services"]["luxnix"]["lxAiLocal"]["cluster"]
    assert cluster["api"] == args["api"]
    pod = cluster["job"]["spec"]["template"]["spec"]
    assert pod["nodeSelector"]["kubernetes.io/hostname"] == node
    assert pod["containers"][0]["args"] == ["--cpus", "6"]
    assert pod["containers"][0]["resources"]["limits"]["cpu"] == "6"
    assert args["kubeconfigFile"] not in json.dumps(pod)
    args["remoteNode"] = "local-node"
    assert render().returncode != 0


def test_mount_admission(config):
    with pytest.raises(ValueError, match="mounts"):
        validate_mounts(config)
    mounted = config.model_copy(
        update={
            "training_root": Path("/inputs"),
            "runs_dir": Path("/outputs"),
            "backbone_checkpoint": Path("/inputs/checkpoints/../unapproved.pt"),
        }
    )
    with pytest.raises(ValueError, match="checkpoint"):
        validate_mounts(mounted)
