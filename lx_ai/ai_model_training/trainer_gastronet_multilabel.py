# lx_ai/ai_model_training/trainer_gastronet_multilabel.py
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypedDict, cast

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from lx_ai.ai_model_config.config import TrainingConfig

from lx_ai.ai_model_dataset.dataset import (
    EndoMultiLabelDataset,
    MultiLabelDatasetSpec,
)
from lx_ai.utils.data_loader_for_model_input import build_dataset_for_training

from lx_ai.ai_model.model_backbones import create_multilabel_model
from lx_ai.ai_model.losses import compute_class_weights, focal_loss_with_mask
from lx_ai.ai_model_matrics.metrics import (
    MetricsResult,
    PosOnlyMetrics,
    PosOnlyPerLabelResult,
    compute_metrics,
    compute_pos_only_metrics,
    compute_pos_only_metrics_per_label,
)

from lx_ai.training.bucket_logic import build_bucket_key, compute_bucket
from lx_ai.training.bucket_snapshot import save_bucket_snapshot

from lx_ai.utils.logging_utils import (
    decision_section,
    decision_subsection,
    kv,
    soft_line,
    subsection,
    table_header,
    _style,
    _BOLD,
    _CYAN,
    _MAGENTA,
)
from lx_ai.data_validation import write_data_validation_report
from lx_ai.data_validation.distribution_report import (
    print_data_validation_report_to_console,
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

    def indices(group: Sequence[object]) -> List[int]:
        return sorted(i for gid in group for i in groups[gid])

    subsection("DATASET SPLIT (GROUP-WISE BY old_examination_id)")
    _print_split_counts("Groups", len(train_g), len(val_g), len(test_g), n_groups)
    print("-" * 80)
    print(f"{'Total':<12} {n_groups:<10d} {100.0:>6.1f} %")
    return indices(train_g), indices(val_g), indices(test_g)


def _print_split_counts(unit: str, train: int, val: int, test: int, total: int) -> None:
    table_header("Split", unit, "Percentage")
    for name, count in (("Train", train), ("Validation", val), ("Test", test)):
        pct = 100.0 * count / total if total else 0.0
        print(f"{name:<12} {count:<10d} {pct:>6.1f} %")


def _print_dataset_source_summary(
    dataset_ids_per_frame: List[int],
    video_ids: List[int],
    frame_ids: List[int],
    annotators_per_frame: List[List[Any]],
) -> None:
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

    _print_split_counts(
        "Samples", len(train_indices), len(val_indices), len(test_indices), n_total
    )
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
        candidate_breakdowns = entry.get("candidate_breakdowns", [])
        for row in candidate_breakdowns:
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

        decision_subsection("Decision")
        if candidate_breakdowns:
            best = min(
                candidate_breakdowns,
                key=lambda x: (x["total_score"], x["bucket_id"]),
            )

            kv("Selected bucket", best["bucket_id"])
            kv("Winning score", f"{best['total_score']:.6f}")
            kv(
                "Reason",
                "Minimum total score after simulating this video in every bucket",
            )
        else:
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


@dataclass
class _LabelSupport:
    positive: int = 0
    negative: int = 0
    known: int = 0
    unknown: int = 0

    def add(self, value: int | None, known: bool) -> None:
        if not known:
            self.unknown += 1
            return
        self.known += 1
        if value == 1:
            self.positive += 1
        elif value == 0:
            self.negative += 1


def _print_dataset_video_label_support(
    *,
    dataset_ids_per_frame: List[int],
    video_ids: List[int],
    label_vectors: List[List[Optional[int]]],
    label_masks: List[List[int]],
    labels_any: Sequence[Any],
) -> None:
    if (
        not dataset_ids_per_frame
        or not video_ids
        or not label_vectors
        or not label_masks
        or not labels_any
    ):
        return

    def empty_counts() -> List[_LabelSupport]:
        return [_LabelSupport() for _ in labels_any]

    def print_counts(counts: List[_LabelSupport]) -> None:
        table_header(
            "LabelIdx", "LabelName", "PosFrames", "NegFrames", "Known", "Unknown"
        )
        for j, count in enumerate(counts):
            print(
                f"{j:<12}{_label_name(labels_any[j]):<20}"
                f"{count.positive:<12}{count.negative:<12}"
                f"{count.known:<12}{count.unknown:<12}"
            )
        print("─" * 80)

    dataset_counts: Dict[int, List[_LabelSupport]] = defaultdict(empty_counts)
    video_counts: Dict[tuple[int, int], List[_LabelSupport]] = defaultdict(empty_counts)
    dataset_to_videos: Dict[int, set[int]] = defaultdict(set)
    for ds_id, vid_id, vec, mask in zip(
        dataset_ids_per_frame, video_ids, label_vectors, label_masks
    ):
        dataset_to_videos[ds_id].add(vid_id)
        by_dataset = dataset_counts[ds_id]
        by_video = video_counts[ds_id, vid_id]
        for j in range(len(labels_any)):
            known = int(mask[j]) == 1
            value = vec[j] if known else None
            by_dataset[j].add(value, known)
            by_video[j].add(value, known)

    subsection("DATASET LABEL SUPPORT")
    for ds_id in sorted(dataset_to_videos):
        print(_style(f"  Dataset {ds_id}", _BOLD, _MAGENTA))
        print_counts(dataset_counts[ds_id])

    subsection("VIDEO LABEL SUPPORT BY DATASET")
    for ds_id in sorted(dataset_to_videos):
        print(_style(f"  Dataset {ds_id}", _BOLD, _MAGENTA))
        for vid_id in sorted(dataset_to_videos[ds_id]):
            print(_style(f"    Video {vid_id}", _BOLD, _CYAN))
            print_counts(video_counts[ds_id, vid_id])


def _tensor_row_as_floats(x: torch.Tensor, max_items: int = 12) -> List[float]:
    """
    Pylance-friendly conversion for debug printing (avoids Tensor.tolist() Unknown warnings).
    """
    arr = x.detach().to("cpu").flatten().numpy()
    return [float(v) for v in arr[:max_items]]


def _has_any_known_negative(targets: torch.Tensor, masks: torch.Tensor) -> bool:
    t = targets.to(dtype=torch.int64)
    m = masks.to(dtype=torch.int64)
    return bool(((m == 1) & (t == 0)).any().item())


def _print_per_label_metrics(
    split: str,
    labels_any: Sequence[Any],
    metrics: MetricsResult | None,
    positive_metrics: PosOnlyPerLabelResult | None,
) -> None:
    if metrics is not None:
        subsection(f"{split} PER-LABEL METRICS")
        table_header("Label", "Prec", "Rec", "F1", "Support")

        for j, stats in enumerate(metrics["per_label"]):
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

    elif positive_metrics is not None:
        subsection(f"{split} PER-LABEL METRICS (POSITIVES-ONLY)")
        table_header("Label", "Recall+", "MeanProb+", "PosSup", "Known", "Unknown")

        for j, pos_stats in enumerate(positive_metrics["per_label"]):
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


def train_gastronet_multilabel(config: TrainingConfig) -> TrainResult:
    data = build_dataset_for_training(config=config)

    image_paths = [Path(p) for p in data["image_paths"]]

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
        for bucket_id in sorted(bucket_sizes.keys(), key=lambda x: int(x)):
            print(f"{bucket_id:<12} {bucket_sizes[bucket_id]:<12d}")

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

    if not bucket_map or not bucket_ids_per_sample:
        bucket_map = {}
        num_buckets = config.bucket_policy.num_buckets

        for fid, exam_id in zip(frame_ids, old_exam_ids):
            key = build_bucket_key(
                frame_id=fid,
                old_examination_id=exam_id,
            )
            bucket_map[key] = compute_bucket(key, num_buckets)

    if config.save_bucket_snapshot:

        def buckets(indices: List[int]) -> List[int]:
            if bucket_ids_per_sample:
                return sorted({bucket_ids_per_sample[i] for i in indices})
            return sorted(
                {
                    bucket_map[build_bucket_key(frame_ids[i], old_exam_ids[i])]
                    for i in indices
                }
            )

        save_bucket_snapshot(
            bucket_map=bucket_map,
            train_buckets=buckets(train_indices),
            val_buckets=buckets(val_indices),
            test_buckets=buckets(test_indices),
            dataset_ids=config.dataset_ids,
            bucket_policy=config.bucket_policy.to_meta(),
        )

    # MultiLabelDatasetSpec requires None exactly where mask == 0.
    if config.treat_unlabeled_as_negative:
        for i, vec in enumerate(label_vectors):
            label_vectors[i] = [0 if x is None else int(x) for x in vec]
            label_masks[i] = [1] * len(vec)
    else:
        label_vectors = [
            [None if x is None else int(x) for x in vec] for vec in label_vectors
        ]
        label_masks = [[int(x is not None) for x in vec] for vec in label_vectors]

    reports_dir = Path(config.runs_dir) / f"dataset_{config.dataset_uuid}_reports"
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

    # Load JSON back for console printing
    report = json.loads(json_path.read_text(encoding="utf-8"))
    print_data_validation_report_to_console(report)

    subsection("DATA VALIDATION REPORTS")
    kv("JSON report", json_path)
    kv("Label CSV", label_csv)
    kv("Exam CSV", exam_csv)

    full_spec = MultiLabelDatasetSpec(
        image_paths=image_paths,
        label_vectors=label_vectors,
        label_masks=label_masks,
        image_size=224,
    )
    full_ds = EndoMultiLabelDataset(full_spec)

    def subset(indices: List[int]) -> EndoMultiLabelDataset:
        spec = MultiLabelDatasetSpec(
            image_paths=[full_spec.image_paths[i] for i in indices],
            label_vectors=[full_spec.label_vectors[i] for i in indices],
            label_masks=[full_spec.label_masks[i] for i in indices],
            image_size=full_spec.image_size,
        )
        return EndoMultiLabelDataset(spec)

    def loader(
        dataset: EndoMultiLabelDataset, *, shuffle: bool = False
    ) -> DataLoader[Any]:
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=4,
            pin_memory=True,
        )

    train_ds = subset(train_indices)
    val_ds = subset(val_indices) if val_indices else None
    test_ds = subset(test_indices) if test_indices else None
    train_loader = loader(train_ds, shuffle=True)
    val_loader = loader(val_ds) if val_ds is not None else None
    test_loader = loader(test_ds) if test_ds is not None else None

    # Device
    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    # Model
    model = create_multilabel_model(
        backbone_name=config.backbone_name,
        num_labels=len(labels_any),
        backbone_checkpoint=config.backbone_checkpoint,
        freeze_backbone=config.freeze_backbone,
    )
    model.to(device)

    # Class weights
    class_weights = compute_class_weights(full_ds.labels, full_ds.masks).to(device)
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

    def batch_loss(
        logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        return focal_loss_with_mask(
            logits=logits,
            targets=targets,
            masks=masks,
            class_weights=class_weights,
            alpha=config.alpha_focal,
            gamma=config.gamma_focal,
        )

    def evaluate(
        batches: DataLoader[Any], *, validation: bool
    ) -> tuple[
        float, MetricsResult | None, PosOnlyMetrics | None, PosOnlyPerLabelResult | None
    ]:
        model.eval()
        loss_sum = 0.0
        predictions: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        with torch.no_grad():
            for imgs, y, m in batches:
                imgs = imgs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                logits = model(imgs)
                loss_sum += float(batch_loss(logits, y, m).item())
                predictions.append(logits)
                targets.append(y)
                masks.append(m)

        mean_loss = loss_sum / max(len(predictions), 1)
        logits = torch.cat(predictions, dim=0)
        all_targets = torch.cat(targets, dim=0)
        all_masks = torch.cat(masks, dim=0)
        if config.treat_unlabeled_as_negative or _has_any_known_negative(
            all_targets, all_masks
        ):
            metrics = compute_metrics(logits, all_targets, all_masks, threshold=0.5)
            return mean_loss, metrics, None, None

        if validation:
            subsection("WARNING")
            print(
                "  No known negatives in validation (mask==1 & target==0 never occurs)."
            )
            print(
                "  Precision/Accuracy/F1 are not meaningful in positives-only evaluation."
            )
        else:
            subsection("WARNING (TEST)")
            print("  No known negatives in test set.")
            print(
                "  Precision/Accuracy/F1 are not meaningful (positives-only evaluation)."
            )
        return (
            mean_loss,
            None,
            compute_pos_only_metrics(logits, all_targets, all_masks, threshold=0.5),
            compute_pos_only_metrics_per_label(
                logits, all_targets, all_masks, threshold=0.5
            ),
        )

    history: Dict[str, Any] = {"train_loss": [], "val_loss": [], "test_loss": None}
    # ------------------------------------------------------------------
    # Track validation F1 or positives-only loss
    # ------------------------------------------------------------------
    best_score = float("-inf")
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
        train_loss_sum = 0.0
        train_batches = 0

        for imgs, y, m in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = batch_loss(logits, y, m)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)
        history["train_loss"].append(train_loss)

        if val_loader is not None:
            val_loss, val_metrics, val_pos_metrics, val_pos_per_label_metrics = (
                evaluate(val_loader, validation=True)
            )
            history["val_loss"].append(val_loss)
        else:
            val_metrics = val_pos_metrics = val_pos_per_label_metrics = None
            history["val_loss"].append(None)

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

        _print_per_label_metrics(
            "VAL", labels_any, val_metrics, val_pos_per_label_metrics
        )

        # Maximize F1 with known negatives. For positives-only validation minimize loss.
        if val_metrics is not None:
            current = float(val_metrics["f1"])
            improved = current > best_score
        elif val_pos_metrics is not None:
            current = float(val_loss)
            improved = best_epoch is None or current < best_score
        else:
            continue
        if improved:
            best_score = current
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    # ------------------------------------------------------------------
    # Restore best model (if validation was used)
    # ------------------------------------------------------------------
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        if config.treat_unlabeled_as_negative:
            print(
                f"\n[MODEL SELECTION] Best validation F1 = {best_score:.4f} "
                f"at epoch {best_epoch}. Restored best model."
            )
        else:
            print(
                f"\n[MODEL SELECTION] Positives-only eval: selected epoch {best_epoch} "
                f"with best val_loss={best_score:.6f}. Restored best model."
            )
    else:
        print("\n[MODEL SELECTION] No validation split. Using last epoch model.")

    # -------------------------
    # Test
    # -------------------------
    if test_loader is not None:
        test_loss, test_metrics, test_pos_metrics, test_pos_per_label_metrics = (
            evaluate(test_loader, validation=False)
        )
        history["test_loss"] = test_loss
    else:
        test_metrics = test_pos_metrics = test_pos_per_label_metrics = None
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

    _print_per_label_metrics(
        "TEST", labels_any, test_metrics, test_pos_per_label_metrics
    )

    # Save
    runs_dir = Path(config.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"dataset_{config.dataset_uuid}_{config.backbone_name}_v{config.labelset_version_to_train}_multilabel"
    model_path = runs_dir / f"{run_name}.pth"
    meta_path = runs_dir / f"{run_name}_meta.json"

    torch.save(model.state_dict(), model_path)

    if best_epoch is not None:
        if config.treat_unlabeled_as_negative:
            print(
                f"[SAVE] Saved BEST model from epoch {best_epoch} "
                f"(val_f1={best_score:.4f})"
            )
        else:
            print(
                f"[SAVE] Saved BEST model from epoch {best_epoch} "
                f"(best_val_loss={best_score:.6f})"
            )
    else:
        print("[SAVE] Saved last epoch model (no validation available)")

    meta: Dict[str, Any] = {
        "config": config.to_ddict(),
        "labelset": labelset_any,
        "used_label_names": [_label_name(lbl) for lbl in labels_any],
        "used_label_indices_original": kept_indices,
        "history": history,
        "test_metrics_final": test_metrics,
        "bucket_policy": data.get("bucket_policy"),
        "bucket_sizes": data.get("bucket_sizes"),
        "role_sizes": data.get("role_sizes"),
    }

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "history": history,
    }
