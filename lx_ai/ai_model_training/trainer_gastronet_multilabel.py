# lx_ai/ai_model_training/trainer_gastronet_multilabel.py
from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypedDict, cast

import numpy as np
import torch
from endoreg_db.utils.file_operations import atomic_write_file
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from lx_ai.ai_model.losses import TrainingFocalLoss, compute_class_weights
from lx_ai.ai_model.model_backbones import create_multilabel_model
from lx_ai.ai_model_config.config import TrainingConfig
from lx_ai.ai_model_dataset.dataset import (
    EndoMultiLabelDataset,
    MultiLabelDatasetSpec,
    TorchSample,
)
from lx_ai.ai_model_matrics.metrics import (
    compute_metrics,
    compute_pos_only_metrics,
    compute_pos_only_metrics_per_label,
)
from lx_ai.data_validation import write_data_validation_report
from lx_ai.data_validation.distribution_report import (
    print_data_validation_report_to_console,
)
from lx_ai.training.bucket_logic import build_bucket_key, compute_bucket
from lx_ai.training.bucket_snapshot import save_bucket_snapshot
from lx_ai.utils.data_loader_for_model_input import build_dataset_for_training
from lx_ai.utils.logging_utils import (
    _BOLD,
    _CYAN,
    _MAGENTA,
    _style,
    decision_section,
    decision_subsection,
    event,
    kv,
    soft_line,
    subsection,
    table_header,
)


# -----------------------------------------------------------------------------
# Typed shapes (Pylance clarity)
# -----------------------------------------------------------------------------
class TrainResult(TypedDict):
    model_path: str
    meta_path: str
    history: Dict[str, Any]


def _is_mapping(obj: Any) -> bool:
    return isinstance(obj, dict)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if _is_mapping(obj):
        return cast(dict[str, Any], obj).get(key, default)
    return getattr(obj, key, default)


def _label_name(lbl: Any) -> str:
    n = _get(lbl, "name", None)
    if isinstance(n, str) and n.strip():
        return n.strip()
    return "<unnamed>"


def _label_has_version(lbl: Any, version: int) -> bool:
    versions = _get(lbl, "labelset_versions", None)
    if isinstance(versions, list) and all(isinstance(x, int) for x in versions):
        return version in cast(List[int], versions)

    label_sets = _get(lbl, "label_sets", None)
    if isinstance(label_sets, list):
        for ls in label_sets:
            v = _get(ls, "version", None)
            if isinstance(v, int) and v == version:
                return True

    return False


def filter_labels_by_labelset_version(
    labels: Sequence[Any],
    label_vectors: Sequence[Sequence[Optional[int]]],
    label_masks: Sequence[Sequence[int]],
    target_version: int,
    *,
    labelset: Optional[Any] = None,
) -> Tuple[
    List[List[Optional[int]]],
    List[List[int]],
    List[Any],
    List[int],
]:
    if labelset is not None:
        ls_version = _get(labelset, "version", None)
        if isinstance(ls_version, int) and ls_version == target_version:
            kept = list(range(len(labels)))
            return (
                [list(v) for v in label_vectors],
                [list(m) for m in label_masks],
                list(labels),
                kept,
            )

    kept_indices: List[int] = []
    for idx, lbl in enumerate(labels):
        if _label_has_version(lbl, target_version):
            kept_indices.append(idx)

    if not kept_indices:
        raise ValueError(
            f"No labels match labelset_version_to_train={target_version}. "
            "Either adjust config or provide label membership metadata."
        )

    filtered_vectors: List[List[Optional[int]]] = []
    filtered_masks: List[List[int]] = []

    for vec, mask in zip(label_vectors, label_masks):
        filtered_vectors.append([vec[j] for j in kept_indices])
        filtered_masks.append([mask[j] for j in kept_indices])

    filtered_labels = [labels[j] for j in kept_indices]
    return filtered_vectors, filtered_masks, filtered_labels, kept_indices


def groupwise_split_indices_by_examination(
    frame_ids: Sequence[int],
    old_examination_ids: Sequence[Optional[int]],
    val_split: float,
    test_split: float,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    if len(frame_ids) != len(old_examination_ids):
        raise ValueError("frame_ids and old_examination_ids must have the same length")

    groups: Dict[object, List[int]] = {}
    for idx, (fid, exam_id) in enumerate(zip(frame_ids, old_examination_ids)):
        key: object = exam_id if exam_id is not None else f"no_exam_{fid}"
        groups.setdefault(key, []).append(idx)

    group_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_groups = len(group_ids)
    n_test = int(round(test_split * n_groups))
    n_val = int(round(val_split * n_groups))
    n_train = n_groups - n_val - n_test

    train_g = group_ids[:n_train]
    val_g = group_ids[n_train : n_train + n_val]
    test_g = group_ids[n_train + n_val :]

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for gid in train_g:
        train_idx.extend(groups[gid])
    for gid in val_g:
        val_idx.extend(groups[gid])
    for gid in test_g:
        test_idx.extend(groups[gid])

    train_idx.sort()
    val_idx.sort()
    test_idx.sort()

    subsection("DATASET SPLIT (GROUP-WISE BY old_examination_id)")

    table_header("Split", "Groups", "Percentage")

    total = n_groups
    train_n = len(train_g)
    val_n = len(val_g)
    test_n = len(test_g)

    def _pct(x: int) -> float:
        return 100.0 * x / total if total > 0 else 0.0

    print(f"{'Train':<12} {train_n:<10d} {_pct(train_n):>6.1f} %")
    print(f"{'Validation':<12} {val_n:<10d} {_pct(val_n):>6.1f} %")
    print(f"{'Test':<12} {test_n:<10d} {_pct(test_n):>6.1f} %")
    print("-" * 80)
    print(f"{'Total':<12} {total:<10d} {100.0:>6.1f} %")

    return train_idx, val_idx, test_idx


def _print_dataset_source_summary(
    dataset_ids_per_frame: List[int],
    video_ids: List[int],
    frame_ids: List[int],
    annotators_per_frame: List[List[Any]],
) -> None:
    from collections import defaultdict

    subsection("DATASET SOURCE SUMMARY")

    if not dataset_ids_per_frame or not video_ids:
        print("  No dataset/video source metadata available.")
        return

    dataset_to_videos: Dict[int, set[int]] = defaultdict(set)
    dataset_to_frames: Dict[int, int] = defaultdict(int)
    dataset_to_annotators: Dict[int, set[str]] = defaultdict(set)

    video_to_datasets: Dict[int, set[int]] = defaultdict(set)
    video_to_frames: Dict[int, int] = defaultdict(int)
    video_to_annotators: Dict[int, set[str]] = defaultdict(set)

    for ds_id, vid_id, ann_list in zip(
        dataset_ids_per_frame, video_ids, annotators_per_frame
    ):
        dataset_to_videos[ds_id].add(vid_id)
        dataset_to_frames[ds_id] += 1
        video_to_datasets[vid_id].add(ds_id)
        video_to_frames[vid_id] += 1

        for ann in ann_list:
            ann_str = str(ann)
            dataset_to_annotators[ds_id].add(ann_str)
            video_to_annotators[vid_id].add(ann_str)

    kv("Total datasets used", len(dataset_to_videos))
    kv("Total videos used", len(video_to_datasets))
    kv("Total frames used", len(frame_ids))

    print()
    subsection("DATASET -> VIDEO DISTRIBUTION")
    table_header("Dataset", "Video", "Frames")

    for ds_id in sorted(dataset_to_videos.keys()):
        for vid_id in sorted(dataset_to_videos[ds_id]):
            print(f"{ds_id:<12} {vid_id:<12} {video_to_frames[vid_id]:<12d}")

    print()
    table_header("Dataset", "Videos", "Frames", "Annotators")
    for ds_id in sorted(dataset_to_videos.keys()):
        annotators_str = (
            ", ".join(sorted(dataset_to_annotators[ds_id]))
            if dataset_to_annotators[ds_id]
            else "N/A"
        )
        print(
            f"{ds_id:<12} "
            f"{len(dataset_to_videos[ds_id]):<12d} "
            f"{dataset_to_frames[ds_id]:<12d} "
            f"{annotators_str}"
        )

    print()
    table_header("Video", "Datasets", "Frames", "Annotators")
    for vid_id in sorted(video_to_datasets.keys()):
        datasets_str = ", ".join(str(x) for x in sorted(video_to_datasets[vid_id]))
        annotators_str = (
            ", ".join(sorted(video_to_annotators[vid_id]))
            if video_to_annotators[vid_id]
            else "N/A"
        )
        print(
            f"{vid_id:<12} "
            f"{datasets_str:<12} "
            f"{video_to_frames[vid_id]:<12d} "
            f"{annotators_str}"
        )


def _print_annotation_summary(pos_count: int, neg_count: int) -> None:
    subsection("ANNOTATIONS")
    kv("Positives", pos_count)
    kv("Negatives", neg_count)


def _print_split_summary(
    train_indices: List[int], val_indices: List[int], test_indices: List[int]
) -> None:
    subsection("SPLIT SUMMARY")

    n_total = len(train_indices) + len(val_indices) + len(test_indices)

    def pct(n: int) -> float:
        return 100.0 * n / n_total if n_total > 0 else 0.0

    table_header("Split", "Samples", "Percentage")
    print(f"{'Train':<12} {len(train_indices):<10d} {pct(len(train_indices)):>6.1f} %")
    print(f"{'Validation':<12} {len(val_indices):<10d} {pct(len(val_indices)):>6.1f} %")
    print(f"{'Test':<12} {len(test_indices):<10d} {pct(len(test_indices)):>6.1f} %")
    soft_line(width=60)
    print(f"{'Total':<12} {n_total:<10d} {100.0:>6.1f} %")


def _print_allocation_diagnostics(
    *,
    diagnostics: Dict[str, Any],
    labels_any: Sequence[Any],
) -> None:
    subsection("BUCKET ALLOCATION MODE")
    condition = diagnostics.get("condition", "unknown")

    if condition == "positives_only":
        kv("Condition", "POSITIVES ONLY")
        kv("Meaning", "unknown labels are ignored; no known negatives available")
        kv("Scoring", "positives + frames + dataset spread")
    elif condition == "partial_with_negatives":
        kv("Condition", "PARTIAL LABELS WITH TRUE NEGATIVES")
        kv(
            "Meaning",
            "unknown labels are ignored; true positives and true negatives are both used",
        )
        kv("Scoring", "positives + negatives + known support + frames + dataset spread")
    elif condition == "closed_world":
        kv("Condition", "CLOSED WORLD")
        kv("Meaning", "unknown labels are treated as negatives")
        kv("Scoring", "positives + negatives + frames + dataset spread")
    else:
        kv("Condition", condition)

    subsection("VIDEO GROUPING SUMMARY")
    vg = diagnostics.get("video_grouping", {})
    kv("Total videos", vg.get("total_videos", 0))
    kv("Total frames", vg.get("total_frames", 0))
    kv("Total datasets", vg.get("total_datasets", 0))

    subsection("VIDEO BUCKET REGISTRY SUMMARY")
    kv("Registry path", diagnostics.get("registry_path", "N/A"))
    kv("Existing videos", len(diagnostics.get("existing_videos", [])))
    kv("New videos to assign", len(diagnostics.get("new_videos", [])))

    for entry in diagnostics.get("new_video_decisions", []):
        decision_section("NEW VIDEO BUCKET DECISION")
        kv("Video ID", entry["video_id"])
        kv("Video key", entry["video_key"])
        kv("Frames", entry["frames"])
        kv("Datasets", ", ".join(str(x) for x in entry["datasets"]))
        kv("Mode", entry["condition"])

        decision_subsection("Candidate bucket scores")
        table_header(
            "Bucket", "Total", "Frames", "Videos", "Pos", "Neg", "Known", "Dataset"
        )
        for row in entry.get("candidate_breakdowns", []):
            print(
                f"{row['bucket_id']:<12}"
                f"{row['total_score']:<12.6f}"
                f"{row['frame_score']:<12.6f}"
                f"{row['video_score']:<12.6f}"
                f"{row['pos_score']:<12.6f}"
                f"{row['neg_score']:<12.6f}"
                f"{row['known_score']:<12.6f}"
                f"{row['dataset_score']:<12.6f}"
            )

        """best = sorted(
            entry.get("candidate_breakdowns", []),
            key=lambda x: (x["total_score"], x["bucket_id"]),
        )[0]

        decision_subsection("Decision")
        kv("Selected bucket", best["bucket_id"])
        kv("Winning score", f"{best['total_score']:.6f}")
        kv("Reason", "Minimum total score after simulating this video in every bucket")
        soft_line()"""
        # changed
        candidate_breakdowns = entry.get("candidate_breakdowns", [])

        if candidate_breakdowns:
            best = min(
                candidate_breakdowns,
                key=lambda x: (x["total_score"], x["bucket_id"]),
            )

            decision_subsection("Decision")
            kv("Selected bucket", best["bucket_id"])
            kv("Winning score", f"{best['total_score']:.6f}")
            kv(
                "Reason",
                "Minimum total score after simulating this video in every bucket",
            )
        else:
            decision_subsection("Decision")
            kv("Selected bucket", "N/A")
            kv("Winning score", "N/A")
            kv("Reason", "No candidate bucket scores available in diagnostics")

        soft_line()

    subsection("FINAL VIDEO -> BUCKET ASSIGNMENTS")
    table_header("Video", "Bucket", "Frames", "Datasets")
    for row in diagnostics.get("final_assignments", []):
        ds_str = ", ".join(str(x) for x in row["datasets"])
        print(f"{row['video_id']:<12}{row['bucket']:<12}{row['frames']:<12}{ds_str}")

    subsection("BUCKET BALANCE SUMMARY")
    table_header("Bucket", "Frames", "Videos")
    for row in diagnostics.get("bucket_balance", []):
        print(f"{row['bucket_id']:<12}{row['frames']:<12}{row['videos']:<12}")


def _print_dataset_video_label_support(
    *,
    dataset_ids_per_frame: List[int],
    video_ids: List[int],
    label_vectors: List[List[Optional[int]]],
    label_masks: List[List[int]],
    labels_any: Sequence[Any],
) -> None:
    from collections import defaultdict

    if (
        not dataset_ids_per_frame
        or not video_ids
        or not label_vectors
        or not label_masks
        or not labels_any
    ):
        return

    num_labels = len(labels_any)

    dataset_label_pos: Dict[int, List[int]] = defaultdict(lambda: [0] * num_labels)
    dataset_label_neg: Dict[int, List[int]] = defaultdict(lambda: [0] * num_labels)
    dataset_label_known: Dict[int, List[int]] = defaultdict(lambda: [0] * num_labels)
    dataset_label_unknown: Dict[int, List[int]] = defaultdict(lambda: [0] * num_labels)

    video_label_pos: Dict[tuple[int, int], List[int]] = defaultdict(
        lambda: [0] * num_labels
    )
    video_label_neg: Dict[tuple[int, int], List[int]] = defaultdict(
        lambda: [0] * num_labels
    )
    video_label_known: Dict[tuple[int, int], List[int]] = defaultdict(
        lambda: [0] * num_labels
    )
    video_label_unknown: Dict[tuple[int, int], List[int]] = defaultdict(
        lambda: [0] * num_labels
    )

    dataset_to_videos: Dict[int, set[int]] = defaultdict(set)

    for ds_id, vid_id, vec, mask in zip(
        dataset_ids_per_frame,
        video_ids,
        label_vectors,
        label_masks,
    ):
        dataset_to_videos[ds_id].add(vid_id)

        for j in range(num_labels):
            is_known = int(mask[j]) == 1

            if is_known:
                dataset_label_known[ds_id][j] += 1
                video_label_known[(ds_id, vid_id)][j] += 1

                if vec[j] == 1:
                    dataset_label_pos[ds_id][j] += 1
                    video_label_pos[(ds_id, vid_id)][j] += 1
                elif vec[j] == 0:
                    dataset_label_neg[ds_id][j] += 1
                    video_label_neg[(ds_id, vid_id)][j] += 1
            else:
                dataset_label_unknown[ds_id][j] += 1
                video_label_unknown[(ds_id, vid_id)][j] += 1

    subsection("DATASET LABEL SUPPORT")
    for ds_id in sorted(dataset_to_videos.keys()):
        print(_style(f"  Dataset {ds_id}", _BOLD, _MAGENTA))
        table_header(
            "LabelIdx", "LabelName", "PosFrames", "NegFrames", "Known", "Unknown"
        )

        for j, lbl in enumerate(labels_any):
            pos_count = dataset_label_pos[ds_id][j]
            neg_count = dataset_label_neg[ds_id][j]
            known_count = dataset_label_known[ds_id][j]
            unknown_count = dataset_label_unknown[ds_id][j]

            print(
                f"{j:<12}"
                f"{_label_name(lbl):<20}"
                f"{pos_count:<12}"
                f"{neg_count:<12}"
                f"{known_count:<12}"
                f"{unknown_count:<12}"
            )

        print("─" * 80)

    subsection("VIDEO LABEL SUPPORT BY DATASET")
    for ds_id in sorted(dataset_to_videos.keys()):
        print(_style(f"  Dataset {ds_id}", _BOLD, _MAGENTA))

        for vid_id in sorted(dataset_to_videos[ds_id]):
            print(_style(f"    Video {vid_id}", _BOLD, _CYAN))
            table_header(
                "LabelIdx",
                "LabelName",
                "PosFrames",
                "NegFrames",
                "Known",
                "Unknown",
            )

            for j, lbl in enumerate(labels_any):
                pos_count = video_label_pos[(ds_id, vid_id)][j]
                neg_count = video_label_neg[(ds_id, vid_id)][j]
                known_count = video_label_known[(ds_id, vid_id)][j]
                unknown_count = video_label_unknown[(ds_id, vid_id)][j]

                print(
                    f"{j:<12}"
                    f"{_label_name(lbl):<20}"
                    f"{pos_count:<12}"
                    f"{neg_count:<12}"
                    f"{known_count:<12}"
                    f"{unknown_count:<12}"
                )

            print("─" * 80)


def _tensor_row_as_floats(x: torch.Tensor, max_items: int = 12) -> List[float]:
    """
    Pylance-friendly conversion for debug printing (avoids Tensor.tolist() Unknown warnings).
    """
    arr = x.detach().to("cpu").flatten().numpy()
    out = [float(v) for v in arr[:max_items]]
    return out


def _has_any_known_negative(targets: torch.Tensor, masks: torch.Tensor) -> bool:
    t = targets.to(dtype=torch.int64)
    m = masks.to(dtype=torch.int64)
    return bool(((m == 1) & (t == 0)).any().item())


def _loader(
    dataset: EndoMultiLabelDataset,
    config: TrainingConfig,
    device: torch.device,
    *,
    training: bool,
) -> DataLoader[TorchSample]:
    workers = config.loader_workers if training else 0
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=config.prefetch_factor if workers else None,
        pin_memory=device.type == "cuda",
        multiprocessing_context="spawn" if workers else None,
    )


@torch.inference_mode()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader[TorchSample],
    device: torch.device,
    criterion: TrainingFocalLoss,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = loader.dataset
    if not isinstance(dataset, EndoMultiLabelDataset):
        raise TypeError("Evaluation requires an EndoMultiLabelDataset")
    model.eval()
    total = torch.zeros((), device=device)
    # Reserve one CPU buffer. Never retain all evaluation outputs on the accelerator.
    logits = torch.empty_like(dataset.labels)
    offset = 0
    for images, targets, masks in loader:
        output = model(images.to(device, non_blocking=True))
        total += criterion(
            output,
            targets.to(device, non_blocking=True),
            masks.to(device, non_blocking=True),
        )
        logits[offset : offset + len(output)].copy_(output)
        offset += len(output)
    loss = total.item() / len(loader)
    if offset != len(logits) or not math.isfinite(loss):
        raise ValueError("Incomplete or non-finite evaluation")
    return loss, logits, dataset.labels, dataset.masks


def train_gastronet_multilabel(
    config: TrainingConfig, *, run_id: str | None = None
) -> TrainResult:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else torch.device(config.device)
    )
    if config.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a supported CUDA device")
    torch.manual_seed(config.random_seed)
    random.seed(config.random_seed)
    np.random.seed(config.random_seed % 2**32)
    runs_dir = config.runs_dir
    if runs_dir is None:
        raise ValueError("Training requires a resolved runs directory")
    data = build_dataset_for_training(config=config)

    image_paths_str: List[str] = data["image_paths"]
    image_paths: List[Path] = [Path(p) for p in image_paths_str]

    label_vectors: List[List[Optional[int]]] = data["label_vectors"]
    label_masks: List[List[int]] = data["label_masks"]
    labels_any: List[Any] = cast(List[Any], data["labels"])
    labelset_any: Any = data["labelset"]
    frame_ids: List[int] = data.get("frame_ids", list(range(len(image_paths))))
    old_exam_ids: List[Optional[int]] = data.get(
        "old_examination_ids", [None] * len(image_paths)
    )
    dataset_ids_per_frame: List[int] = data.get("dataset_ids_per_frame", [])
    video_ids: List[int] = data.get("video_ids", [])
    annotators_per_frame: List[List[Any]] = data.get("annotators_per_frame", [])
    train_indices = data["train_indices"]
    val_indices = data["val_indices"]
    test_indices = data["test_indices"]

    (
        label_vectors,
        label_masks,
        labels_any,
        kept_indices,
    ) = filter_labels_by_labelset_version(
        labels=labels_any,
        label_vectors=label_vectors,
        label_masks=label_masks,
        target_version=config.labelset_version_to_train,
        labelset=labelset_any,
    )

    if not train_indices:
        raise ValueError("No training samples")
    if run_id is not None:
        event(
            "training.data",
            run=run_id,
            train=len(train_indices),
            validation=len(val_indices),
            test=len(test_indices),
            labels=len(labels_any),
            workers=config.loader_workers,
            batch_size=config.batch_size,
            bf16=config.bf16,
        )
    else:
        annotation_positive_count = int(data.get("annotation_positive_count", 0))
        annotation_negative_count = int(data.get("annotation_negative_count", 0))
        allocation_diagnostics = data.get("allocation_diagnostics", {})

        _print_annotation_summary(
            pos_count=annotation_positive_count,
            neg_count=annotation_negative_count,
        )

        subsection("LABEL SPACE (AFTER FILTERING)")
        print(f"  Total labels kept: {len(labels_any)}\n")

        table_header("New idx", "Label ID", "Label name")

        for new_idx, lbl in enumerate(labels_any):
            lbl_id = _get(lbl, "id", None)
            name = _label_name(lbl)
            print(f"{new_idx:<10} {str(lbl_id):<10} {name}")

        subsection("DATASET SUMMARY")
        kv("Dataset UUID", config.dataset_uuid)
        kv("Samples (frames)", len(image_paths))
        kv("Labels (filtered)", len(labels_any))

        _print_dataset_source_summary(
            dataset_ids_per_frame=dataset_ids_per_frame,
            video_ids=video_ids,
            frame_ids=frame_ids,
            annotators_per_frame=annotators_per_frame,
        )

        _print_dataset_video_label_support(
            dataset_ids_per_frame=dataset_ids_per_frame,
            video_ids=video_ids,
            label_vectors=label_vectors,
            label_masks=label_masks,
            labels_any=labels_any,
        )

        subsection("BUCKET SPLIT POLICY")

        bucket_policy = data.get("bucket_policy", {})
        bucket_sizes = data.get("bucket_sizes", {})
        role_sizes = data.get("role_sizes", {})

        kv("Num buckets", bucket_policy.get("num_buckets", "N/A"))
        kv("Validation buckets", bucket_policy.get("validation_buckets", []))
        kv("Test buckets", bucket_policy.get("test_buckets", []))
        kv("Train buckets", bucket_policy.get("train_buckets", []))

        if bucket_sizes:
            print()
            table_header("Bucket", "Frames")
            for bucket_name in sorted(bucket_sizes, key=int):
                print(f"{bucket_name:<12} {bucket_sizes[bucket_name]:<12d}")

        if role_sizes:
            print()
            table_header("Split", "Frames")
            for split_name in ("train", "val", "test"):
                if split_name in role_sizes:
                    print(f"{split_name:<12} {role_sizes[split_name]:<12d}")

        _print_allocation_diagnostics(
            diagnostics=allocation_diagnostics,
            labels_any=labels_any,
        )
        _print_split_summary(
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
        )

    # ---------------------------------------------------------
    # BUILD BUCKET SNAPSHOT MAP
    # Prefer allocator-produced bucket_map if present.
    # Fallback to old frame/exam hashing only for backward compatibility.
    # ---------------------------------------------------------

    bucket_map = data.get("bucket_map", {})
    bucket_ids_per_sample = data.get("bucket_ids_per_sample", [])

    if config.save_bucket_snapshot and (not bucket_map or not bucket_ids_per_sample):
        bucket_map = {}
        num_buckets = config.bucket_policy.num_buckets

        for fid, exam_id in zip(frame_ids, old_exam_ids):
            key = build_bucket_key(
                frame_id=fid,
                old_examination_id=exam_id,
            )
            bucket_id = compute_bucket(key, num_buckets)
            bucket_map[key] = bucket_id

    # ---------------------------------------------------------
    # OPTIONAL SNAPSHOT SAVE
    # ---------------------------------------------------------

    if config.save_bucket_snapshot:
        if bucket_ids_per_sample:
            train_bucket_ids = sorted({bucket_ids_per_sample[i] for i in train_indices})
            val_bucket_ids = sorted({bucket_ids_per_sample[i] for i in val_indices})
            test_bucket_ids = sorted({bucket_ids_per_sample[i] for i in test_indices})
        else:
            train_bucket_ids = sorted(
                {
                    bucket_map[build_bucket_key(frame_ids[i], old_exam_ids[i])]
                    for i in train_indices
                }
            )
            val_bucket_ids = sorted(
                {
                    bucket_map[build_bucket_key(frame_ids[i], old_exam_ids[i])]
                    for i in val_indices
                }
            )
            test_bucket_ids = sorted(
                {
                    bucket_map[build_bucket_key(frame_ids[i], old_exam_ids[i])]
                    for i in test_indices
                }
            )

        save_bucket_snapshot(
            bucket_map=bucket_map,
            train_buckets=train_bucket_ids,
            val_buckets=val_bucket_ids,
            test_buckets=test_bucket_ids,
            dataset_ids=config.dataset_ids,
            bucket_policy=config.bucket_policy.to_meta(),
        )

    # Apply unlabeled semantics
    if config.treat_unlabeled_as_negative:
        for i in range(len(label_vectors)):
            vec = label_vectors[i]
            new_vec: List[Optional[int]] = []
            new_mask: List[int] = []
            for x in vec:
                if x is None:
                    new_vec.append(0)
                    new_mask.append(1)
                else:
                    new_vec.append(int(x))
                    new_mask.append(1)
            label_vectors[i] = new_vec
            label_masks[i] = new_mask
    else:
        # Keep UNKNOWN labels as None (mask=0). Do NOT convert None -> 0 here,
        # because MultiLabelDatasetSpec enforces None <-> mask==0 semantics.
        cleaned_vectors: List[List[Optional[int]]] = []
        cleaned_masks: List[List[int]] = []

        for vec in label_vectors:
            v2: List[Optional[int]] = []
            m2: List[int] = []

            for x in vec:
                if x is None:
                    v2.append(None)
                    m2.append(0)
                else:
                    v2.append(int(x))
                    m2.append(1)

            cleaned_vectors.append(v2)
            cleaned_masks.append(m2)

        label_vectors = cleaned_vectors
        label_masks = cleaned_masks

    reports_dir = runs_dir / f"dataset_{config.dataset_uuid}_reports"
    json_path, label_csv, exam_csv = write_data_validation_report(
        out_dir=reports_dir,
        dataset_uuid=config.dataset_uuid,
        labels_any=labels_any,
        label_vectors=label_vectors,
        label_masks=label_masks,
        frame_ids=frame_ids,
        old_examination_ids=old_exam_ids,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )

    if run_id is None:
        print_data_validation_report_to_console(
            json.loads(json_path.read_text(encoding="utf-8"))
        )
        subsection("DATA VALIDATION REPORTS")
        kv("JSON report", json_path)
        kv("Label CSV", label_csv)
        kv("Exam CSV", exam_csv)

    def subset(
        indices: Sequence[int],
        paths: Sequence[Path] = image_paths,
        vectors: Sequence[list[int | None]] = label_vectors,
        masks: Sequence[list[int]] = label_masks,
    ) -> EndoMultiLabelDataset:
        return EndoMultiLabelDataset(
            MultiLabelDatasetSpec(
                image_paths=[paths[i] for i in indices],
                label_vectors=[vectors[i] for i in indices],
                label_masks=[masks[i] for i in indices],
            )
        )

    train_ds = subset(train_indices)
    train_loader = _loader(train_ds, config, device, training=True)
    val_loader = (
        _loader(subset(val_indices), config, device, training=False)
        if val_indices
        else None
    )
    test_loader = (
        _loader(subset(test_indices), config, device, training=False)
        if test_indices
        else None
    )
    split_meta = {
        key: data.get(key) for key in ("bucket_policy", "bucket_sizes", "role_sizes")
    }
    del subset, data, label_vectors, label_masks, image_paths, image_paths_str

    # Model
    model = create_multilabel_model(
        backbone_name=config.backbone_name,
        num_labels=len(labels_any),
        backbone_checkpoint=config.backbone_checkpoint,
        freeze_backbone=config.freeze_backbone,
    )
    model.to(device)

    # Class weights
    class_weights = compute_class_weights(train_ds.labels, train_ds.masks).to(device)
    criterion = TrainingFocalLoss(
        class_weights, alpha=config.alpha_focal, gamma=config.gamma_focal
    )
    subsection("CLASS WEIGHTS")
    kv("First 8 weights", _tensor_row_as_floats(class_weights, max_items=8))

    # Optimizer + scheduler
    head_params = list(model.classifier.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": config.lr_head},
            {"params": backbone_params, "lr": config.lr_backbone},
        ]
    )

    base_lrs = [float(config.lr_head), float(config.lr_backbone)]

    scheduler: Optional[CosineAnnealingLR]
    warmup_epochs: int

    if config.use_scheduler:
        warmup_epochs = max(config.warmup_epochs, 0)
        t_max = max(config.num_epochs - warmup_epochs, 1)
        scheduler = CosineAnnealingLR(optimizer, T_max=t_max, eta_min=config.min_lr)
        print(
            f"[LR] warmup_epochs={warmup_epochs}, T_max={t_max}, min_lr={config.min_lr}"
        )
    else:
        scheduler = None
        warmup_epochs = 0
        print("[LR] No scheduler.")

    history: Dict[str, Any] = {"train_loss": [], "val_loss": [], "test_loss": None}
    # ------------------------------------------------------------------
    # Track validation F1 when negatives are known, otherwise validation loss.
    # ------------------------------------------------------------------
    best_score = None
    best_metric = None
    best_epoch = None
    best_state_dict = None

    for epoch in range(1, config.num_epochs + 1):
        if scheduler is not None:
            if warmup_epochs > 0 and epoch <= warmup_epochs:
                warmup_factor = epoch / float(warmup_epochs)
                for i, pg in enumerate(optimizer.param_groups):
                    pg["lr"] = base_lrs[i] * warmup_factor
            else:
                scheduler.step()

        # Train
        model.train()
        started = perf_counter()
        total = torch.zeros((), device=device)
        seen = 0
        for step, (imgs, y, m) in enumerate(train_loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config.bf16):
                logits = model(imgs)
            loss = criterion(logits, y, m)
            loss.backward()
            optimizer.step()
            total += loss.detach()
            seen += len(imgs)
            if step == len(train_loader) or step % config.log_interval == 0:
                train_loss = total.item() / step
                if not math.isfinite(train_loss):
                    raise ValueError("Non-finite training loss")
                if run_id is not None:
                    elapsed = perf_counter() - started
                    event(
                        "training.progress",
                        run=run_id,
                        epoch=epoch,
                        epochs=config.num_epochs,
                        step=step,
                        steps=len(train_loader),
                        samples=seen,
                        samples_per_second=round(seen / elapsed, 2),
                        loss=train_loss,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else None,
                    )
        history["train_loss"].append(train_loss)
        val_metrics = None
        val_pos_metrics = None
        val_pos_per_label_metrics = None

        if val_loader is not None:
            val_loss, all_val_logits, all_val_targets, all_val_masks = _evaluate(
                model, val_loader, device, criterion
            )
            history["val_loss"].append(val_loss)
            if (not config.treat_unlabeled_as_negative) and (
                not _has_any_known_negative(all_val_targets, all_val_masks)
            ):
                subsection("WARNING")
                print(
                    "  No known negatives in validation (mask==1 & target==0 never occurs)."
                )
                print(
                    "  Precision/Accuracy/F1 are not meaningful in positives-only evaluation."
                )
                val_pos_metrics = compute_pos_only_metrics(
                    logits=all_val_logits,
                    targets=all_val_targets,
                    masks=all_val_masks,
                    threshold=0.5,
                )
                val_pos_per_label_metrics = compute_pos_only_metrics_per_label(
                    logits=all_val_logits,
                    targets=all_val_targets,
                    masks=all_val_masks,
                    threshold=0.5,
                )
                val_metrics = None
            else:
                val_pos_metrics = None
                val_pos_per_label_metrics = None
                val_metrics = compute_metrics(
                    logits=all_val_logits,
                    targets=all_val_targets,
                    masks=all_val_masks,
                    threshold=0.5,
                )

            #
        else:
            history["val_loss"].append(None)

        if run_id is not None:
            event(
                "training.epoch",
                run=run_id,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=history["val_loss"][-1],
                val_f1=val_metrics["f1"] if val_metrics else None,
                lr=optimizer.param_groups[0]["lr"],
            )
        subsection(f"EPOCH {epoch}/{config.num_epochs}")
        if val_metrics is not None:
            print(
                f"[EPOCH {epoch:03d}/{config.num_epochs:03d}] "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"val_f1={val_metrics['f1']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f}"
            )
        elif val_pos_metrics is not None:
            print(
                f"[EPOCH {epoch:03d}/{config.num_epochs:03d}] "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"val_recall_pos={val_pos_metrics['recall_pos']:.4f} "
                f"val_mean_prob_pos={val_pos_metrics['mean_prob_pos']:.4f} "
                f"(positives-only eval)"
            )
        else:
            print(
                f"[EPOCH {epoch:03d}/{config.num_epochs:03d}] "
                f"train_loss={train_loss:.4f} "
                f"(validation disabled)"
            )

        if val_metrics is not None:
            subsection("VAL PER-LABEL METRICS")
            table_header("Label", "Prec", "Rec", "F1", "Support")

            for j, stats in enumerate(val_metrics["per_label"]):
                name = _label_name(labels_any[j])
                p = stats["precision"]
                r = stats["recall"]
                f = stats["f1"]
                sup = stats["support"]

                if p is None:
                    print(f"{name:20s} {'N/A':>8} {'N/A':>8} {'N/A':>8} {sup:8d}")
                else:
                    print(f"{name:20s} {p:8.4f} {r:8.4f} {f:8.4f} {sup:8d}")

            print("-" * 60)

        elif val_pos_per_label_metrics is not None:
            subsection("VAL PER-LABEL METRICS (POSITIVES-ONLY)")
            table_header("Label", "Recall+", "MeanProb+", "PosSup", "Known", "Unknown")

            for j, pos_stats in enumerate(val_pos_per_label_metrics["per_label"]):
                name = _label_name(labels_any[j])
                r = pos_stats["recall_pos"]
                mp = pos_stats["mean_prob_pos"]
                ps = pos_stats["positive_support"]
                kc = pos_stats["known_count"]
                uc = pos_stats["unknown_count"]

                if r is None or mp is None:
                    print(f"{name:20s} {'N/A':>8} {'N/A':>10} {ps:8d} {kc:8d} {uc:8d}")
                else:
                    print(f"{name:20s} {r:8.4f} {mp:10.4f} {ps:8d} {kc:8d} {uc:8d}")

            print("-" * 80)

        # Open-world validation can have explicit negatives. Choose the metric
        # from the measured data, independently of the unknown-label policy.
        if val_loader is not None:
            metric = "val_f1" if val_metrics is not None else "val_loss"
            score = float(val_metrics["f1"]) if val_metrics is not None else val_loss
            if best_score is None or (
                score > best_score if val_metrics is not None else score < best_score
            ):
                best_score = score
                best_epoch = epoch
                best_metric = metric
                best_state_dict = {
                    k: v.detach().to("cpu", copy=True)
                    for k, v in model.state_dict().items()
                }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        del best_state_dict
        print(
            f"[MODEL SELECTION] Restored epoch {best_epoch} ({best_metric}={best_score:.6f})"
        )
    else:
        print("[MODEL SELECTION] No validation split. Using last epoch model.")

    # -------------------------
    # Test
    # -------------------------
    history["test_loss"] = None
    test_metrics = None
    test_pos_per_label_metrics = None
    test_pos_metrics = None

    if test_loader is not None:
        test_loss, all_test_logits, all_test_targets, all_test_masks = _evaluate(
            model, test_loader, device, criterion
        )
        history["test_loss"] = test_loss
        if (not config.treat_unlabeled_as_negative) and (
            not _has_any_known_negative(all_test_targets, all_test_masks)
        ):
            subsection("WARNING (TEST)")
            print("  No known negatives in test set.")
            print(
                "  Precision/Accuracy/F1 are not meaningful (positives-only evaluation)."
            )

            test_metrics = None
            test_pos_metrics = compute_pos_only_metrics(
                logits=all_test_logits,
                targets=all_test_targets,
                masks=all_test_masks,
                threshold=0.5,
            )
            test_pos_per_label_metrics = compute_pos_only_metrics_per_label(
                logits=all_test_logits,
                targets=all_test_targets,
                masks=all_test_masks,
                threshold=0.5,
            )
        else:
            test_pos_metrics = None
            test_pos_per_label_metrics = None
            test_metrics = compute_metrics(
                logits=all_test_logits,
                targets=all_test_targets,
                masks=all_test_masks,
                threshold=0.5,
            )
    else:
        print("[TEST] Skipped (no test split)")

    if history["test_loss"] is not None:
        print(f"[TEST] test_loss={history['test_loss']:.4f}")

    subsection("TEST METRICS (FINAL)")
    if test_metrics is not None:
        print(f"  Precision : {test_metrics['precision']:.4f}")
        print(f"  Recall    : {test_metrics['recall']:.4f}")
        print(f"  F1-score  : {test_metrics['f1']:.4f}")
        print(f"  Accuracy  : {test_metrics['accuracy']:.4f}")
        print(
            f"  TP / FP / TN / FN : "
            f"{test_metrics['tp']} / {test_metrics['fp']} / "
            f"{test_metrics['tn']} / {test_metrics['fn']}"
        )
    elif test_pos_metrics is not None:
        print(f"  Recall (positives only) : {test_pos_metrics['recall_pos']:.4f}")
        print(f"  Mean prob on positives  : {test_pos_metrics['mean_prob_pos']:.4f}")
        print(f"  Num positives evaluated : {test_pos_metrics['num_pos']}")
    else:
        print("  Test skipped.")

    if test_metrics is not None:
        subsection("TEST PER-LABEL METRICS")
        table_header("Label", "Prec", "Rec", "F1", "Support")

        for j, stats in enumerate(test_metrics["per_label"]):
            name = _label_name(labels_any[j])
            p = stats["precision"]
            r = stats["recall"]
            f = stats["f1"]
            sup = stats["support"]

            if p is None:
                print(f"{name:20s} {'N/A':>8} {'N/A':>8} {'N/A':>8} {sup:8d}")
            else:
                print(f"{name:20s} {p:8.4f} {r:8.4f} {f:8.4f} {sup:8d}")

        print("-" * 60)

    elif test_pos_per_label_metrics is not None:
        subsection("TEST PER-LABEL METRICS (POSITIVES-ONLY)")
        table_header("Label", "Recall+", "MeanProb+", "PosSup", "Known", "Unknown")

        for j, pos_stats in enumerate(test_pos_per_label_metrics["per_label"]):
            name = _label_name(labels_any[j])
            r = pos_stats["recall_pos"]
            mp = pos_stats["mean_prob_pos"]
            ps = pos_stats["positive_support"]
            kc = pos_stats["known_count"]
            uc = pos_stats["unknown_count"]

            if r is None or mp is None:
                print(f"{name:20s} {'N/A':>8} {'N/A':>10} {ps:8d} {kc:8d} {uc:8d}")
            else:
                print(f"{name:20s} {r:8.4f} {mp:10.4f} {ps:8d} {kc:8d} {uc:8d}")

        print("-" * 80)

    # Save

    run_name = f"dataset_{config.dataset_uuid}_{config.backbone_name}_v{config.labelset_version_to_train}_multilabel"
    model_path = runs_dir / f"{run_name}.pth"
    meta_path = runs_dir / f"{run_name}_meta.json"

    with io.BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        atomic_write_file(
            destination=model_path, content=[buffer.getvalue()], file_mode=0o600
        )

    selected_epoch = best_epoch or config.num_epochs
    print(f"[SAVE] Saved model from epoch {selected_epoch}")
    selection = {"epoch": selected_epoch, "metric": best_metric, "score": best_score}
    meta: Dict[str, Any] = {
        "config": config.to_ddict(),
        "labelset": labelset_any,
        "used_label_names": [_label_name(lbl) for lbl in labels_any],
        "used_label_indices_original": kept_indices,
        "history": history,
        "test_metrics_final": test_metrics,
        "test_positive_metrics": test_pos_metrics,
        "selection": selection,
        **split_meta,
        "run_id": run_id,
    }

    atomic_write_file(
        destination=meta_path,
        content=[json.dumps(meta, indent=2, allow_nan=False).encode()],
        file_mode=0o600,
    )

    if run_id is not None:
        event("training.saved", run=run_id, **selection, test_loss=history["test_loss"])
    return {
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "history": history,
    }
