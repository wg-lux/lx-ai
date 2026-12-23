# lx_ai/utils/data_loader_for_model_input.py
from __future__ import annotations
import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, TypedDict

from pydantic import ConfigDict, Field, field_validator, model_validator

from lx_ai.ai_model_config.config import TrainingConfig

from lx_ai.integrations.endoreg_db.database import (
    get_database_repository,
)

from lx_ai.utils.data_loader_for_model_training import (
    build_image_multilabel_dataset,
    validate_label_rows,
)
from lx_ai.ai_model_split.bucket_integrity_checker import verify_bucket_integrity
from lx_ai.ai_model_split.video_bucket_allocator import (
    assign_buckets_with_persistent_video_registry,
)
from lx_ai.ai_model_split.split_sanity_checker import verify_split_disjointness

from lx_dtypes.models.base.app_base_model.pydantic.AppBaseModel import AppBaseModel
from lx_ai.utils.temporal_frame_sampler import sample_annotations_temporally


DEFAULT_IMAGE_DIR = Path(
    os.getenv("LEGACY_IMAGE_DIR", "data/legacy_images/images")
).expanduser()

DEFAULT_JSONL_PATH = Path(
    os.getenv("LEGACY_JSONL_PATH", "data/legacy_images/legacy_img_dicts.jsonl")
).expanduser()

DEFAULT_LABELS: List[str] = [
    "appendix",
    "blood",
    "ileocaecalvalve",
    "ileum",
    "low_quality",
    "outside",
    "polyp",
    "water_jet",
    "wound",
]


# -----------------------------------------------------------------------------
# Output contract (trainer compatibility)
# -----------------------------------------------------------------------------
class LabelInfo(TypedDict):
    id: int
    name: str


class LabelSetInfo(TypedDict, total=False):
    id: int
    name: str
    version: int
    labels: List[LabelInfo]


class ImageMultilabelDatasetDataDict(TypedDict):
    image_paths: List[str]
    label_vectors: List[List[Optional[int]]]
    label_masks: List[List[int]]
    labels: List[LabelInfo]
    labelset: LabelSetInfo
    frame_ids: List[int]
    old_examination_ids: List[Optional[int]]
    train_indices: List[int]
    val_indices: List[int]
    test_indices: List[int]
    bucket_policy: Dict[str, Any]
    bucket_sizes: Dict[str, int]
    role_sizes: Dict[str, int]
    dataset_ids_per_frame: List[int]
    video_ids: List[int]
    annotators_per_frame: List[List[Any]]
    bucket_ids_per_sample: List[int]
    bucket_map: Dict[str, int]
    annotation_positive_count: int
    annotation_negative_count: int
    allocation_diagnostics: Dict[str, Any]


def _empty_labelset_info() -> LabelSetInfo:
    # Typed default factory for a TypedDict (Pylance-safe)
    return {}


# -----------------------------------------------------------------------------
# JSONL record schema (your legacy input)
# -----------------------------------------------------------------------------
class LegacyJsonlRecord(AppBaseModel):
    """
    One line from legacy_img_dicts.jsonl

    Example:
      {"labels": ["appendix","polyp"], "old_examination_id": 25, "old_id": 479228, "filename": "479228.jpg"}
    """

    model_config = getattr(AppBaseModel, "model_config", ConfigDict()) | ConfigDict(
        extra="forbid"
    )

    labels: List[str] = Field(default_factory=list)
    old_examination_id: Optional[int] = None
    old_id: int
    filename: str

    @field_validator("filename")
    @classmethod
    def _filename_not_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("filename must be a non-empty string")
        return s


# -----------------------------------------------------------------------------
# Validated dataset model (internal)
# -----------------------------------------------------------------------------
class ImageMultilabelDataset(AppBaseModel):
    """
    Same structure as old Django output, but validated + JSON-friendly.

    NOTE:
      - image_paths is List[Path] internally (safer),
      - but to_ddict returns List[str] for trainer compatibility.
    """

    model_config = getattr(AppBaseModel, "model_config", ConfigDict()) | ConfigDict(
        extra="forbid"
    )

    image_paths: List[Path] = Field(..., min_length=1)
    label_vectors: List[List[Optional[int]]] = Field(..., min_length=1)
    label_masks: List[List[int]] = Field(..., min_length=1)

    # ✅ Pylance-safe now (LabelInfo is known + base model is typed for checking)
    labels: List[LabelInfo] = Field(default_factory=list)

    # ✅ TypedDict needs typed default_factory
    labelset: LabelSetInfo = Field(default_factory=_empty_labelset_info)

    frame_ids: List[int] = Field(..., min_length=1)
    old_examination_ids: List[Optional[int]] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_alignment(self) -> "ImageMultilabelDataset":
        n = len(self.image_paths)

        if len(self.label_vectors) != n or len(self.label_masks) != n:
            raise ValueError(
                "image_paths, label_vectors, label_masks must have same length. "
                f"Got image_paths={n}, label_vectors={len(self.label_vectors)}, label_masks={len(self.label_masks)}"
            )

        if len(self.frame_ids) != n or len(self.old_examination_ids) != n:
            raise ValueError(
                "frame_ids and old_examination_ids must align with samples. "
                f"Got frame_ids={len(self.frame_ids)}, old_examination_ids={len(self.old_examination_ids)}, samples={n}"
            )

        validate_label_rows(self.label_vectors, self.label_masks)
        return self

    def to_ddict(self) -> ImageMultilabelDatasetDataDict:
        return {
            "image_paths": [str(p) for p in self.image_paths],
            "label_vectors": self.label_vectors,
            "label_masks": self.label_masks,
            "labels": self.labels,
            "labelset": self.labelset,
            "frame_ids": self.frame_ids,
            "old_examination_ids": self.old_examination_ids,
        }


# -----------------------------------------------------------------------------
# Core loader helpers
# -----------------------------------------------------------------------------
def _read_jsonl(path: Path) -> Iterable[LegacyJsonlRecord]:
    path = path.expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {line_no} in {str(path)}: {e}"
                ) from e
            yield LegacyJsonlRecord.model_validate(obj)


@dataclass(frozen=True)
class BuildStats:
    total: int
    kept: int
    missing_files: int
    unknown_labels_count: int
    unknown_labels_unique: int


def _build_from_legacy_jsonl(
    *,
    image_dir: Path,
    jsonl_path: Path,
    labels_in_order: Sequence[str],
    assume_missing_is_negative: bool,
    require_existing_files: bool,
) -> tuple[ImageMultilabelDataset, BuildStats]:
    image_dir = image_dir.expanduser().resolve()
    jsonl_path = jsonl_path.expanduser().resolve()

    label_to_idx: Dict[str, int] = {name: i for i, name in enumerate(labels_in_order)}
    labels_info: List[LabelInfo] = [
        {"id": i, "name": name} for i, name in enumerate(labels_in_order)
    ]

    # Minimal labelset metadata (trainer/debug-friendly)
    labelset_info: LabelSetInfo = {
        "id": 1,
        "name": "legacy_jsonl_labelset",
        "version": 2,
        "labels": labels_info,
    }

    image_paths: List[Path] = []
    label_vectors: List[List[Optional[int]]] = []
    label_masks: List[List[int]] = []
    frame_ids: List[int] = []
    old_examination_ids: List[Optional[int]] = []

    unknown_labels_seen: Dict[str, int] = {}
    missing_files = 0
    total = 0
    kept = 0

    for rec in _read_jsonl(jsonl_path):
        total += 1

        img_path = (image_dir / rec.filename).expanduser().resolve()
        if require_existing_files and not img_path.is_file():
            missing_files += 1
            continue

        # Mode A: missing label => 0, mask=1 (supervised closed world)
        # Mode B: missing label => None, mask=0 (unknown like old DB case)
        if assume_missing_is_negative:
            vec: List[Optional[int]] = [0] * len(labels_in_order)
            mask: List[int] = [1] * len(labels_in_order)
        else:
            vec = [None] * len(labels_in_order)
            mask = [0] * len(labels_in_order)

        for name in rec.labels:
            idx = label_to_idx.get(name)
            if idx is None:
                unknown_labels_seen[name] = unknown_labels_seen.get(name, 0) + 1
                continue
            vec[idx] = 1
            mask[idx] = 1

        image_paths.append(img_path)
        label_vectors.append(vec)
        label_masks.append(mask)
        frame_ids.append(int(rec.old_id))
        old_examination_ids.append(rec.old_examination_id)
        kept += 1

    ds = ImageMultilabelDataset(
        image_paths=image_paths,
        label_vectors=label_vectors,
        label_masks=label_masks,
        labels=labels_info,
        labelset=labelset_info,
        frame_ids=frame_ids,
        old_examination_ids=old_examination_ids,
    )

    stats = BuildStats(
        total=total,
        kept=kept,
        missing_files=missing_files,
        unknown_labels_count=sum(unknown_labels_seen.values()),
        unknown_labels_unique=len(unknown_labels_seen),
    )
    return ds, stats


# -----------------------------------------------------------------------------
# Public API (KEEP NAME STABLE like old project)
# -----------------------------------------------------------------------------
def build_dataset_for_training(
    *,
    config: TrainingConfig,
) -> ImageMultilabelDatasetDataDict:
    """Load the selected source and validate its persistent video-based split."""
    if config.data_source == "jsonl":
        ds_model, _ = _build_from_legacy_jsonl(
            image_dir=DEFAULT_IMAGE_DIR,
            jsonl_path=config.jsonl_path,
            labels_in_order=DEFAULT_LABELS,
            assume_missing_is_negative=config.treat_unlabeled_as_negative,
            require_existing_files=True,
        )
        ds = ds_model.to_ddict()
        pos = neg = 0
    elif config.data_source == "postgres":
        annotations = []
        repository = get_database_repository()
        for ds_id in config.dataset_ids:
            anns = repository.get_annotations(ds_id)

            temporal_sampling = getattr(config, "temporal_sampling", None)

            if temporal_sampling and getattr(temporal_sampling, "enabled", False):
                anns = sample_annotations_temporally(
                    anns,
                    enabled=temporal_sampling.enabled,
                    max_frames_per_sequence=temporal_sampling.max_frames_per_sequence,
                    min_distance_frames=temporal_sampling.min_distance_frames,
                    sequence_gap_frames=temporal_sampling.sequence_gap_frames,
                    split_on_label_change=temporal_sampling.split_on_label_change,
                    rare_label_aware=temporal_sampling.rare_label_aware,
                )

            from lx_ai.utils.frame_materializer import ensure_training_frames_available

            frame_materialization = getattr(config, "frame_materialization", None)

            if frame_materialization and getattr(
                frame_materialization, "enabled", False
            ):
                anns = ensure_training_frames_available(
                    annotations=anns,
                    output_root=getattr(
                        frame_materialization,
                        "output_root",
                        "data/frames/generated",
                    ),
                    fps=getattr(frame_materialization, "fps", 50.0),
                    ext=getattr(frame_materialization, "ext", "jpg"),
                    overwrite=getattr(frame_materialization, "overwrite", False),
                )

            annotations.extend(anns)

        raw_values = [a.get("value") for a in annotations]
        pos = sum(1 for v in raw_values if v is not None and bool(v))
        neg = sum(1 for v in raw_values if v is not None and not bool(v))

        labelset = repository.get_labelset(
            labelset_id=config.labelset_id,
            labelset_version=config.labelset_version_to_train,
        )

        ds = build_image_multilabel_dataset(
            dataset_uuid=config.dataset_uuid,
            annotations=annotations,
            labelset=labelset,
            treat_unlabeled_as_negative=config.treat_unlabeled_as_negative,
        )

    else:
        raise ValueError(f"Unknown data_source={config.data_source!r}")

    label_names = [
        str(lbl.get("name", "<unnamed>"))
        if isinstance(lbl, dict)
        else str(getattr(lbl, "name", "<unnamed>"))
        for lbl in ds["labels"]
    ]

    assign_res = assign_buckets_with_persistent_video_registry(
        config=config,
        video_ids=ds["video_ids"],
        dataset_ids_per_frame=ds["dataset_ids_per_frame"],
        label_vectors=ds["label_vectors"],
        label_masks=ds["label_masks"],
        label_names=label_names,
    )

    verify_bucket_integrity(
        frame_ids=ds["frame_ids"],
        old_examination_ids=ds["old_examination_ids"],
        bucket_ids=assign_res["bucket_ids_per_sample"],
        video_ids=ds["video_ids"],
    )

    verify_split_disjointness(
        train_indices=assign_res["train_indices"],
        val_indices=assign_res["val_indices"],
        test_indices=assign_res["test_indices"],
    )

    ds["train_indices"] = assign_res["train_indices"]
    ds["val_indices"] = assign_res["val_indices"]
    ds["test_indices"] = assign_res["test_indices"]
    ds["bucket_policy"] = config.bucket_policy.to_meta()
    ds["bucket_sizes"] = assign_res["bucket_sizes"]
    ds["role_sizes"] = assign_res["role_sizes"]
    ds["bucket_ids_per_sample"] = assign_res["bucket_ids_per_sample"]
    ds["bucket_map"] = assign_res["bucket_map"]
    ds["annotation_positive_count"] = pos
    ds["annotation_negative_count"] = neg
    ds["allocation_diagnostics"] = assign_res["diagnostics"]

    return ds


def load_labelset(config, labelset_id: int, labelset_version: int):
    """Backward-compatible labelset loading function."""

    repository = get_database_repository()

    return repository.get_labelset(
        labelset_id=labelset_id,
        labelset_version=labelset_version,
    )
