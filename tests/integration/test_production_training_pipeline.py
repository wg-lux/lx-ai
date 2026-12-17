from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from lx_ai.ai_model_config.config import TrainingConfig
from lx_ai.ai_model_split.video_bucket_registry import VideoBucketRegistry
from lx_ai.ai_model_training import trainer_gastronet_multilabel as trainer
from lx_ai.integrations.endoreg_db import media
from lx_ai.integrations.endoreg_db.media import legacy_bridge
from lx_ai.utils import data_loader_for_model_input as loader


# ============================================================
# COLORED TEST DIAGNOSTICS
# ============================================================


def passed(message: str) -> None:
    print(f"\033[92m[PASS] {message}\033[0m", flush=True)


def info(message: str) -> None:
    print(f"\033[93m[INFO] {message}\033[0m", flush=True)


# ============================================================
# ISOLATED TEST RUNTIME
# ============================================================


@pytest.fixture
def isolated_runtime(monkeypatch):
    """
    Create a completely isolated runtime.

    Development and production databases, media, checkpoints,
    registries and model outputs must not be modified.
    """

    with TemporaryDirectory(prefix="lx-ai-pipeline-test-") as directory:
        root = Path(directory).resolve()
        training_root = root / "model_training"

        info(f"Isolated runtime: {root}")

        runtime_paths = {
            "DATA_DIR": root,
            "CONF_DIR": root / "conf",
            "STORAGE_DIR": root / "storage",
            "FRAME_DIR": root / "frames",
            "FRAME_MATERIALIZATION_OUTPUT_ROOT": root / "frames/generated",
            "TRAINING_ROOT": training_root,
            "CHECKPOINTS_DIR": training_root / "checkpoints",
            "RUNS_DIR": training_root / "runs",
            "BUCKET_SNAPSHOT_DIR": training_root / "buckets",
            "ENDOREG_DB_PLAINTEXT_TMP_DIR": root / "plaintext",
        }

        for variable, path in runtime_paths.items():
            path.mkdir(parents=True, exist_ok=True)
            monkeypatch.setenv(variable, str(path))

        monkeypatch.setenv("FRAME_PATH_REMAP_SOURCE", "")

        monkeypatch.setenv("FRAME_PATH_REMAP_TARGET", "")

        yield root

    assert not root.exists()

    passed(
        "Temporary test runtime removed. "
        "Development and production directories were not targeted."
    )


# ============================================================
# SYNTHETIC DATASET AND LABELSET
# ============================================================


def make_annotations(root: Path):
    """
    Build two synthetic datasets containing six videos.

    Every video has five original frames.
    Frames contain positive, negative and unknown labels.
    """

    labels = [
        {"id": 11, "name": "polyp"},
        {"id": 12, "name": "instrument"},
        {"id": 13, "name": "blood"},
        {"id": 14, "name": "water_jet"},
    ]

    annotations = {
        1: [],
        2: [],
    }

    annotation_id = 1

    for video_id in range(101, 107):
        dataset_id = 1 if video_id <= 103 else 2

        for frame_number in [0, 10, 20, 30, 40]:
            frame_id = video_id * 100 + frame_number

            frame = {
                "id": frame_id,
                "video_id": video_id,
                "old_examination_id": video_id,
                "frame_number": frame_number,
                "timestamp": frame_number / 50.0,
                "file_path": str(root / "outdated_frames"),
                "relative_path": f"frame_{frame_id}.jpg",
                "video_fps": 50.0,
            }

            # Positive and explicitly negative annotations.
            values = {
                11: True,
                12: video_id % 2 == 1,
                13: video_id % 2 == 0,
            }

            # Water jet remains unknown in odd-numbered videos.
            if video_id % 2 == 0:
                values[14] = True

            for label in labels:
                if label["id"] not in values:
                    continue

                annotations[dataset_id].append(
                    {
                        "annotation_id": annotation_id,
                        "dataset_id": dataset_id,
                        "frame": deepcopy(frame),
                        "label": deepcopy(label),
                        "value": values[label["id"]],
                        "annotator": "regression_test",
                    }
                )

                annotation_id += 1

    labelset = {
        "id": 5,
        "version": 2,
        "labels": labels,
    }

    return annotations, labelset


# ============================================================
# TRAINING YAML CONFIGURATION
# ============================================================


def make_config(root: Path, closed_world: bool):
    training_root = root / "model_training"

    values = {
        "dataset_uuid": "regression_ds",
        "data_source": "postgres",
        "dataset_ids": [1, 2],
        "labelset_id": 5,
        "labelset_version_to_train": 2,
        "treat_unlabeled_as_negative": closed_world,
        "base_dir": str(root),
        "training_root": str(training_root),
        "checkpoints_dir": str(training_root / "checkpoints"),
        "runs_dir": str(training_root / "runs"),
        "create_dirs": True,
        "backbone_name": "resnet50_random",
        "backbone_checkpoint": None,
        "freeze_backbone": True,
        "num_epochs": 1,
        "batch_size": 2,
        "lr_head": 0.001,
        "lr_backbone": 0.0001,
        "gamma_focal": 2.0,
        "alpha_focal": 0.25,
        "use_scheduler": False,
        "warmup_epochs": 0,
        "device": "cpu",
        "random_seed": 42,
        "bucket_policy": {
            "num_buckets": 3,
            "validation_buckets": [1],
            "test_buckets": [2],
        },
        "temporal_sampling": {
            "enabled": True,
            "max_frames_per_sequence": 2,
            "min_distance_frames": 20,
            "sequence_gap_frames": 100,
            "split_on_label_change": True,
            "rare_label_aware": True,
        },
        "frame_materialization": {
            "enabled": True,
            "output_root": str(root / "frames/generated"),
            "fps": None,
            "ext": "jpg",
            "overwrite": False,
        },
        "save_bucket_snapshot": True,
    }

    config_path = root / "training.yaml"

    config_path.write_text(
        yaml.safe_dump(values),
        encoding="utf-8",
    )

    config = TrainingConfig.from_yaml_file(config_path)

    assert config.dataset_ids == [1, 2]
    assert config.labelset_id == 5
    assert config.labelset_version_to_train == 2

    assert config.treat_unlabeled_as_negative == closed_world

    passed("Training YAML loaded and validated")

    return config


# ============================================================
# COMPLETE TRAINING PIPELINE
# ============================================================


@pytest.mark.parametrize(
    "closed_world",
    [False, True],
    ids=[
        "unknown-masked",
        "unknown-as-negative",
    ],
)
def test_complete_training_pipeline(
    isolated_runtime,
    monkeypatch,
    closed_world,
):
    """
    Execute the actual LX-AI training pipeline using synthetic
    database annotations and generated JPEG images.

    Only the external repository and media adapter are mocked.
    Dataset building, sampling, splitting, training, metrics
    and artifact generation use the actual LX-AI code.
    """

    root = isolated_runtime
    config = make_config(root, closed_world)

    annotations, labelset = make_annotations(root)

    # ========================================================
    # DATABASE REPOSITORY
    # ========================================================

    repository = Mock()

    repository.get_annotations.side_effect = lambda dataset_id: deepcopy(
        annotations[dataset_id]
    )

    repository.get_labelset.return_value = deepcopy(labelset)

    monkeypatch.setattr(
        loader,
        "get_database_repository",
        lambda: repository,
    )

    # ========================================================
    # MEDIA MATERIALIZATION ADAPTER
    # ========================================================

    annotation_index = {
        row["annotation_id"]: row for rows in annotations.values() for row in rows
    }

    generated_frames = set()

    def materialize_frames(
        *,
        annotation_ids,
        output_root,
        fps,
        ext,
        overwrite,
    ):
        # Preserve native timing configuration.
        assert fps is None
        assert ext == "jpg"
        assert overwrite is False

        output_root = Path(output_root)

        assert output_root == root / "frames/generated"

        result = {}

        for annotation_id in annotation_ids:
            frame = annotation_index[annotation_id]["frame"]

            path = (
                output_root
                / f"video_{frame['video_id']}"
                / f"frame_{frame['id']}.{ext}"
            )

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Multiple annotations for the same frame
            # must reuse one generated image.
            if not path.exists():
                Image.new(
                    "RGB",
                    (64, 64),
                    color=(
                        frame["id"] % 255,
                        frame["frame_number"] % 255,
                        frame["video_id"] % 255,
                    ),
                ).save(path)

                generated_frames.add(path)

            result[annotation_id] = path

        return result

    adapter = Mock()

    adapter.materialize_frames.side_effect = materialize_frames

    monkeypatch.setattr(
        media,
        "EndoRegDBMediaAdapter",
        lambda: adapter,
    )

    # ========================================================
    # PERSISTENT VIDEO BUCKET REGISTRY
    # ========================================================

    registry_path = (
        config.training_root / "bucket_registry" / "video_bucket_registry.json"
    )

    registry = VideoBucketRegistry.load(
        path=registry_path,
        num_buckets=3,
    )

    # Three existing videos.
    # Three additional videos will receive new assignments.

    existing_assignments = {
        "video:101": 0,
        "video:103": 1,
        "video:105": 2,
    }

    for video_key, bucket_id in existing_assignments.items():
        registry.set(video_key, bucket_id)

    registry.save()

    assert registry_path.is_file()

    # ========================================================
    # ACTUAL DATASET CONSTRUCTION
    # ========================================================

    data = loader.build_dataset_for_training(config=config)

    assert set(data["dataset_ids_per_frame"]) == {1, 2}

    assert set(data["video_ids"]) == set(range(101, 107))

    # 30 original frames -> 12 selected frames.

    assert len(data["frame_ids"]) == 12

    assert len(set(data["frame_ids"])) == 12

    assert Counter(data["video_ids"]) == {video_id: 2 for video_id in range(101, 107)}

    assert len(generated_frames) == 12

    passed("Two datasets and six videos loaded")

    # ========================================================
    # MATERIALIZED PATH PRIORITY
    # ========================================================

    for image_path in data["image_paths"]:
        path = Path(image_path)

        assert path.is_file()
        assert path.stat().st_size > 0

        assert path.is_relative_to(root / "frames/generated")

    passed("Materialized paths override outdated frame paths")

    # ========================================================
    # TEMPORAL SAMPLING
    # ========================================================

    for video_id in range(101, 107):
        coordinates = [
            frame_id % 100
            for frame_id, vid in zip(
                data["frame_ids"],
                data["video_ids"],
            )
            if vid == video_id
        ]

        assert sorted(coordinates) == [0, 20]

    passed("Temporal sampling and zero-based frame identity")

    # ========================================================
    # LABEL SPACE AND UNKNOWN LABEL SEMANTICS
    # ========================================================

    label_ids = [label["id"] for label in data["labels"]]

    assert label_ids == [11, 12, 13, 14]

    for video_id, vector, mask in zip(
        data["video_ids"],
        data["label_vectors"],
        data["label_masks"],
    ):
        if video_id % 2 == 1:
            if closed_world:
                assert vector == [1, 1, 0, 0]
                assert mask == [1, 1, 1, 1]

            else:
                assert vector == [1, 1, 0, None]
                assert mask == [1, 1, 1, 0]

        else:
            assert vector == [1, 0, 1, 1]
            assert mask == [1, 1, 1, 1]

    passed("Multi-label annotation preservation")

    passed(f"Unknown-label semantics: closed_world={closed_world}")

    # ========================================================
    # SPLIT INTEGRITY AND DATA LEAKAGE
    # ========================================================

    splits = [
        set(data["train_indices"]),
        set(data["val_indices"]),
        set(data["test_indices"]),
    ]

    assert all(splits)

    assert splits[0].isdisjoint(splits[1])
    assert splits[0].isdisjoint(splits[2])
    assert splits[1].isdisjoint(splits[2])

    assert set.union(*splits) == set(range(12))

    video_splits = [{data["video_ids"][i] for i in indices} for indices in splits]

    assert video_splits[0].isdisjoint(video_splits[1])

    assert video_splits[0].isdisjoint(video_splits[2])

    assert video_splits[1].isdisjoint(video_splits[2])

    passed("Train, validation and test splits are disjoint")

    passed("No video leakage detected")

    # ========================================================
    # REGISTRY ASSIGNMENT VALIDATION
    # ========================================================

    assignments_before = VideoBucketRegistry.load(
        path=registry_path,
        num_buckets=3,
    ).videos

    assert len(assignments_before) == 6

    assert set(assignments_before) == {
        f"video:{video_id}" for video_id in range(101, 107)
    }

    for bucket_id in assignments_before.values():
        assert bucket_id in {0, 1, 2}

    for key, bucket in existing_assignments.items():
        assert assignments_before[key] == bucket

    passed("Existing bucket assignments preserved")

    passed("New videos assigned to valid buckets")

    # ========================================================
    # ACTUAL PYTORCH TRAINING
    # ========================================================

    # Disable multiprocessing only for test portability.

    def single_process_dataloader(*args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs["pin_memory"] = False

        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(
        trainer,
        "DataLoader",
        single_process_dataloader,
    )

    real_model_factory = trainer.create_multilabel_model

    initial_weights = {}

    def capture_initial_weights(*args, **kwargs):
        model = real_model_factory(
            *args,
            **kwargs,
        )

        initial_weights["classifier"] = model.classifier.weight.detach().cpu().clone()

        return model

    monkeypatch.setattr(
        trainer,
        "create_multilabel_model",
        capture_initial_weights,
    )

    previous_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(2)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)

            result = trainer.train_gastronet_multilabel(config)

    finally:
        torch.set_num_threads(previous_threads)

    # ========================================================
    # MODEL ARTIFACT VALIDATION
    # ========================================================

    model_path = Path(result["model_path"])
    meta_path = Path(result["meta_path"])

    assert model_path.is_file()
    assert model_path.stat().st_size > 0
    assert model_path.parent == config.runs_dir

    assert meta_path.is_file()
    assert meta_path.stat().st_size > 0
    assert meta_path.parent == config.runs_dir

    saved_weights = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    assert not torch.equal(
        initial_weights["classifier"],
        saved_weights["classifier.weight"],
    )

    passed("Classifier weights changed during real training")

    # ========================================================
    # METADATA AND METRICS
    # ========================================================

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    assert metadata["used_label_names"] == [
        "polyp",
        "instrument",
        "blood",
        "water_jet",
    ]

    assert metadata["config"]["dataset_ids"] == [1, 2]

    assert metadata["config"]["treat_unlabeled_as_negative"] == closed_world

    history = metadata["history"]

    assert len(history["train_loss"]) == 1

    assert math.isfinite(history["train_loss"][0])

    assert history["val_loss"]

    assert all(
        value is not None and math.isfinite(value) for value in history["val_loss"]
    )

    assert history["test_loss"] is not None

    assert math.isfinite(history["test_loss"])

    metrics = metadata["test_metrics_final"]

    assert metrics is not None

    assert 0.0 <= metrics["f1"] <= 1.0

    expected_known = sum(sum(data["label_masks"][i]) for i in data["test_indices"])

    assert sum(metrics[key] for key in ["tp", "fp", "tn", "fn"]) == expected_known

    passed("Training, validation and test losses are finite")

    passed("Evaluation respects unknown-label masks")

    passed("Model and metadata exported successfully")

    # ========================================================
    # VALIDATION REPORTS
    # ========================================================

    reports_dir = config.runs_dir / "dataset_regression_ds_reports"

    for filename in [
        "data_validation_report.json",
        "label_stats.csv",
        "exam_stats.csv",
    ]:
        report_path = reports_dir / filename

        assert report_path.is_file()
        assert report_path.stat().st_size > 0

    passed("JSON and CSV validation reports generated")

    # ========================================================
    # BUCKET SNAPSHOTS
    # ========================================================

    snapshots = [
        path for path in (config.training_root / "buckets").iterdir() if path.is_dir()
    ]

    assert snapshots

    for filename in [
        "all_bucket_assignments.json",
        "training_buckets.json",
        "validation_buckets.json",
        "test_buckets.json",
        "run_metadata.json",
    ]:
        assert (snapshots[0] / filename).is_file()

    passed("Bucket snapshots generated successfully")

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    assignments_after = VideoBucketRegistry.load(
        path=registry_path,
        num_buckets=3,
    ).videos

    assert assignments_before == assignments_after

    assert len(generated_frames) == 12

    passed("Bucket assignments remain stable across rebuilds")

    passed("Previously materialized frames reused")


# ============================================================
# ACTUAL FFMPEG PTS AND FRAME-NUMBER EXTRACTION
# ============================================================


def test_pts_and_frame_number_extraction(
    isolated_runtime,
):
    """
    Generate a real synthetic MP4 video.

    Verify that native PTS extraction and the supported
    frame-number extraction API select the correct images.

    Supports known Endoreg DB extraction API variants.
    """

    from endoreg_db.utils import ffmpeg_wrapper

    assert shutil.which("ffmpeg"), "FFmpeg is required"

    assert shutil.which("ffprobe"), "FFprobe is required"

    root = isolated_runtime

    source_dir = root / "source_frames"
    source_dir.mkdir()

    colors = [
        (255, 0, 0),  # Frame 0: red
        (0, 255, 0),  # Frame 1: green
        (0, 0, 255),  # Frame 2: blue
        (255, 255, 255),  # Frame 3: white
    ]

    for index, color in enumerate(colors):
        Image.new(
            "RGB",
            (64, 64),
            color,
        ).save(source_dir / f"frame_{index}.png")

    video_path = root / "synthetic_video.mp4"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "4",
            "-i",
            str(source_dir / "frame_%d.png"),
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    assert video_path.is_file()

    passed("Synthetic MP4 video generated")

    # ========================================================
    # DISCOVER ACTUAL NATIVE TIME BASE AND PTS
    # ========================================================

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_streams",
            "-show_entries",
            "stream=time_base:frame=pts",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    evidence = json.loads(probe.stdout)

    timestamps = [int(frame["pts"]) for frame in evidence["frames"]]

    numerator, denominator = map(
        int,
        evidence["streams"][0]["time_base"].split("/"),
    )

    assert len(timestamps) == 4

    assert timestamps == sorted(timestamps)

    assert len(set(timestamps)) == 4

    assert numerator > 0
    assert denominator > 0

    info(f"Native time base: {numerator}/{denominator}")

    info(f"Native presentation timestamps: {timestamps}")

    # ========================================================
    # CANONICAL PTS EXTRACTION
    # ========================================================

    pts_output = root / "pts_extraction"
    ordinal_output = root / "ordinal_extraction"

    pts_output.mkdir()
    ordinal_output.mkdir()

    pts_paths = ffmpeg_wrapper.extract_frames_by_presentation_timestamp(
        video_path,
        pts_output,
        [
            timestamps[0],
            timestamps[2],
        ],
        time_base_num=numerator,
        time_base_den=denominator,
        quality=2,
        ext="jpg",
    )

    assert len(pts_paths) == 2

    # ========================================================
    # FRAME-NUMBER EXTRACTION
    #
    # Known Endoreg DB public API variants:
    #
    # 1. extract_selected_frames_streamed
    # 2. extract_selected_frames
    # 3. extract_frame_range
    #
    # Select an available API. Extraction failures are not
    # suppressed and do not silently trigger another API.
    # ========================================================

    if callable(
        getattr(
            ffmpeg_wrapper,
            "extract_selected_frames_streamed",
            None,
        )
    ):
        info("Using extract_selected_frames_streamed")

        ordinal_result = ffmpeg_wrapper.extract_selected_frames_streamed(
            video_path,
            ordinal_output,
            frame_numbers=[0, 2],
            quality=2,
            ext="jpg",
            fps=None,
        )

        assert set(ordinal_result) == {0, 2}

        ordinal_paths = [
            ordinal_result[0],
            ordinal_result[2],
        ]

    elif callable(
        getattr(
            ffmpeg_wrapper,
            "extract_selected_frames",
            None,
        )
    ):
        info("Using extract_selected_frames")

        ordinal_paths = sorted(
            ffmpeg_wrapper.extract_selected_frames(
                video_path,
                ordinal_output,
                frame_numbers=[0, 2],
                quality=2,
                ext="jpg",
            )
        )

    elif callable(
        getattr(
            ffmpeg_wrapper,
            "extract_frame_range",
            None,
        )
    ):
        info("Using extract_frame_range")

        ordinal_paths = []

        for frame_number in [0, 2]:
            frame_output = ordinal_output / f"request_{frame_number}"

            frame_output.mkdir()

            extracted = ffmpeg_wrapper.extract_frame_range(
                video_path,
                frame_output,
                start_frame=frame_number,
                end_frame=frame_number + 1,
                quality=2,
                ext="jpg",
            )

            assert len(extracted) == 1

            ordinal_paths.append(extracted[0])

    else:
        available = [
            name for name in dir(ffmpeg_wrapper) if name.startswith("extract_")
        ]

        pytest.fail(
            "No supported frame-number extraction API "
            "is exported by Endoreg DB. "
            f"Available functions: {available}"
        )

    assert len(ordinal_paths) == 2

    # ========================================================
    # FRAME IDENTITY VALIDATION
    # ========================================================

    def dominant_channel(path):
        path = Path(path)

        assert path.is_file()
        assert path.stat().st_size > 0

        with Image.open(path) as image:
            rgb = image.convert("RGB").getpixel((32, 32))

        return max(
            range(3),
            key=lambda channel: rgb[channel],
        )

    pts_channels = [dominant_channel(path) for path in sorted(pts_paths)]

    ordinal_channels = [dominant_channel(path) for path in ordinal_paths]

    # Frame 0 = red (channel 0).
    # Frame 2 = blue (channel 2).

    assert pts_channels == [0, 2]

    assert ordinal_channels == [0, 2]

    assert pts_channels == ordinal_channels

    passed("Native PTS extraction preserves frame identity")

    passed("Frame-number extraction preserves frame identity")


# ============================================================
# ENCRYPTION KEY SECURITY CONTRACT
# ============================================================


def test_encrypted_media_requires_application_key(
    monkeypatch,
):
    """
    Encrypted media must not be processed without the
    application encryption key.
    """

    monkeypatch.delenv(
        "LX_ANNOTATE_MASTER_KEY",
        raising=False,
    )

    monkeypatch.delenv(
        "LX_ANNOTATE_MASTER_KEY_FILE",
        raising=False,
    )

    video = SimpleNamespace(pk=101)

    with pytest.raises(
        RuntimeError,
        match="LX_ANNOTATE_MASTER_KEY",
    ):
        legacy_bridge._require_encryption_key_for_video(video)

    passed("Encrypted media without an application key rejected")
