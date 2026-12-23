# lx_ai/ai_model_data_loader/data_loader_for_model_training.py
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    TypedDict,
    TypeGuard,
    cast,
)

from pydantic import ConfigDict, Field, field_validator, model_validator

from lx_dtypes.models.base.app_base_model.pydantic.AppBaseModel import AppBaseModel

# -----------------------------------------------------------------------------
# Types: dataset kind dispatch (same idea as old AIDataSet constants)
# -----------------------------------------------------------------------------
DatasetType = Literal["image"]
AIModelType = Literal["image_multilabel_classification"]


# -----------------------------------------------------------------------------
# Minimal dict-shapes for “future DB models”
# (total=False => keys may be absent; avoids TypedDict “None not assignable” errors)
# -----------------------------------------------------------------------------
class FrameDict(TypedDict, total=False):
    id: int
    file_path: str
    relative_path: str
    resolved_frame_path: str
    frame_number: int
    timestamp: float
    old_examination_id: Optional[int]
    video_id: int


class LabelSetDict(TypedDict, total=False):
    id: int
    name: str
    version: int
    labels: List["LabelDict"]


class LabelDict(TypedDict, total=False):
    id: int
    name: str
    label_sets: List[LabelSetDict]  # optional metadata for inference
    labelset_versions: List[int]  # optional metadata for inference


class AnnotationDict(TypedDict, total=False):
    frame: FrameDict
    label: LabelDict
    value: bool


# -----------------------------------------------------------------------------
# Output contract: must match what trainer expects
# (This matches the old Django builder output keys exactly.)
# -----------------------------------------------------------------------------
class ImageMultilabelDatasetDataDict(TypedDict):
    image_paths: List[str]
    label_vectors: List[List[Optional[int]]]
    label_masks: List[List[int]]
    labels: List[Any]
    labelset: Any
    frame_ids: List[int]
    old_examination_ids: List[Optional[int]]
    dataset_ids_per_frame: List[int]
    video_ids: List[int]
    annotators_per_frame: List[List[Any]]


def validate_label_rows(
    label_vectors: List[List[Optional[int]]], label_masks: List[List[int]]
) -> None:
    """Check widths and binary values for aligned, non-empty training rows."""
    c = len(label_vectors[0])
    if c == 0:
        raise ValueError("label_vectors must have at least one label column (C>0)")

    for i, (vec, mask) in enumerate(zip(label_vectors, label_masks)):
        if len(vec) != c:
            raise ValueError(
                f"label_vectors[{i}] length mismatch: expected {c}, got {len(vec)}"
            )
        if len(mask) != c:
            raise ValueError(
                f"label_masks[{i}] length mismatch: expected {c}, got {len(mask)}"
            )

        for j, m in enumerate(mask):
            if m not in (0, 1):
                raise ValueError(f"label_masks[{i}][{j}] must be 0|1, got {m!r}")

        for j, x in enumerate(vec):
            if x is None:
                continue
            if x not in (0, 1):
                raise ValueError(f"label_vectors[{i}][{j}] must be 0|1|None, got {x!r}")


class ImageMultilabelDataset(AppBaseModel):
    """
    Validated in-memory representation of an image multi-label training dataset.

    Same contract as old Django version:
      - aligned lists by sample index
      - label_vectors entries are 0/1/None
      - label_masks entries are 0/1
    """

    model_config = AppBaseModel.model_config | ConfigDict(extra="forbid")

    # IMPORTANT: use List[Path] here so callers/builders pass Paths (type-safe).
    # We stringify only when dumping (to_ddict) for metadata/trainer compatibility.
    image_paths: List[Path] = Field(..., min_length=1)

    label_vectors: List[List[Optional[int]]] = Field(..., min_length=1)
    label_masks: List[List[int]] = Field(..., min_length=1)

    dataset_ids_per_frame: List[int] = Field(..., min_length=1)
    video_ids: List[int] = Field(..., min_length=1)
    annotators_per_frame: List[List[Any]] = Field(..., min_length=1)

    labels: List[Any] = Field(default_factory=list)
    labelset: Any = Field(...)

    frame_ids: List[int] = Field(..., min_length=1)
    old_examination_ids: List[Optional[int]] = Field(..., min_length=1)

    # ----------------------------
    # Validators
    # ----------------------------
    @field_validator("image_paths", mode="before")
    @classmethod
    def _coerce_image_paths(cls, v: object) -> List[Path]:
        """
        Accept list[str|Path] and return list[Path].
        Note: this makes runtime robust, but builders should still prefer Paths.
        """
        if not isinstance(v, list):
            raise TypeError("image_paths must be a list")

        out: List[Path] = []
        for item in cast(List[object], v):
            if isinstance(item, Path):
                out.append(item.expanduser())
            elif isinstance(item, str):
                out.append(Path(item).expanduser())
            else:
                raise TypeError(
                    f"image_paths items must be str|Path, got {type(item)!r}"
                )
        return out

    @model_validator(mode="after")
    def _validate_alignment(self) -> "ImageMultilabelDataset":
        n = len(self.image_paths)

        if len(self.label_vectors) != n or len(self.label_masks) != n:
            raise ValueError(
                "image_paths, label_vectors, label_masks must have the same length. "
                f"Got image_paths={n}, label_vectors={len(self.label_vectors)}, label_masks={len(self.label_masks)}"
            )

        if len(self.frame_ids) != n or len(self.old_examination_ids) != n:
            raise ValueError(
                "frame_ids and old_examination_ids must align with samples. "
                f"Got image_paths={n}, frame_ids={len(self.frame_ids)}, old_examination_ids={len(self.old_examination_ids)}"
            )

        for name, rows in (
            ("dataset_ids_per_frame", self.dataset_ids_per_frame),
            ("video_ids", self.video_ids),
            ("annotators_per_frame", self.annotators_per_frame),
        ):
            if len(rows) != n:
                raise ValueError(
                    f"{name} must align with samples. Got {len(rows)} vs samples={n}"
                )

        validate_label_rows(self.label_vectors, self.label_masks)
        return self

    # ----------------------------
    # ddict export (trainer compatibility)
    # ----------------------------
    @property
    def ddict(self) -> type[ImageMultilabelDatasetDataDict]:
        return ImageMultilabelDatasetDataDict

    def to_ddict(self) -> ImageMultilabelDatasetDataDict:
        return self.ddict(
            image_paths=[str(p) for p in self.image_paths],
            label_vectors=self.label_vectors,
            label_masks=self.label_masks,
            labels=self.labels,
            labelset=self.labelset,
            frame_ids=self.frame_ids,
            old_examination_ids=self.old_examination_ids,
            dataset_ids_per_frame=self.dataset_ids_per_frame,
            video_ids=self.video_ids,
            annotators_per_frame=self.annotators_per_frame,
        )


# -----------------------------------------------------------------------------
# Small helpers: dict-or-object access (Pylance-safe)
# -----------------------------------------------------------------------------
def _is_mapping(obj: Any) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(obj, Mapping)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if _is_mapping(obj):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _require(obj: Any, key: str) -> Any:
    v = _get(obj, key, None)
    if v is None:
        raise ValueError(f"Required field '{key}' missing on {type(obj)!r}")
    return v


def _resolve_training_frame_path(frame: Any) -> Path:
    """
    Resolve final image path for training.

    Priority:
    1. resolved_frame_path: frame generated/materialized by lx-ai/endoreg-db
    2. file_path + relative_path: existing frame directory behavior

    This keeps old behavior compatible and only uses generated frames when present.
    """
    resolved = _get(frame, "resolved_frame_path", None)
    if resolved:
        return Path(str(resolved)).expanduser().resolve()

    frame_dir = _require(frame, "file_path")
    relative_path = _require(frame, "relative_path")

    if not str(frame_dir).strip():
        raise ValueError("Empty frame directory")

    if not str(relative_path).strip():
        raise ValueError("Empty relative_path")

    raw_frame_dir = Path(str(frame_dir))
    rel_path = Path(str(relative_path))

    remap_source = os.getenv("FRAME_PATH_REMAP_SOURCE", "").strip()
    remap_target = os.getenv("FRAME_PATH_REMAP_TARGET", "").strip()

    if remap_source and remap_target:
        raw_frame_dir_str = str(raw_frame_dir)
        if raw_frame_dir_str.startswith(remap_source):
            raw_frame_dir = Path(
                raw_frame_dir_str.replace(remap_source, remap_target, 1)
            )

    return (raw_frame_dir / rel_path).expanduser().resolve()


def _label_key(label: Any) -> int:
    """
    Stable key for a label:
      - if label.id exists and is int -> use it
      - else fallback to built-in id(label)
    """
    lbl_id = _get(label, "id", None)
    if isinstance(lbl_id, int):
        return lbl_id
    return id(label)


# -----------------------------------------------------------------------------
# LabelSet inference (lx-ai replacement for old DB intersection logic)
# -----------------------------------------------------------------------------
def _infer_labelset_from_annotations(annotations: Sequence[Any]) -> LabelSetDict:
    """
    Old Django logic:
      - collect labels from annotations
      - for each label, collect its label_sets ids
      - intersection across all labels
      - require exactly one common labelset id

    New lx-ai logic:
      - works with dicts OR objects
      - expects each label to provide label_sets metadata if inference is requested
    """
    labels: List[Any] = []
    for ann in annotations:
        lbl = _get(ann, "label", None)
        if lbl is not None:
            labels.append(lbl)

    if not labels:
        raise ValueError("Cannot infer LabelSet: annotations contain no labels.")

    labelset_ids_per_label: List[set[int]] = []

    for lbl in labels:
        label_sets_raw = _get(lbl, "label_sets", None)
        if not isinstance(label_sets_raw, list) or not label_sets_raw:
            raise ValueError(
                f"Cannot infer LabelSet: label '{_get(lbl, 'name', '<unnamed>')}' has no label_sets metadata. "
                "Provide labelset explicitly."
            )

        ids: set[int] = set()
        for ls in cast(List[Any], label_sets_raw):
            ls_id = _get(ls, "id", None)
            if isinstance(ls_id, int):
                ids.add(ls_id)

        if not ids:
            raise ValueError(
                f"Cannot infer LabelSet: label '{_get(lbl, 'name', '<unnamed>')}' has label_sets but no ids. "
                "Provide labelset explicitly."
            )

        labelset_ids_per_label.append(ids)

    # Manual typed intersection (avoids set.intersection(*list) Unknown issues)
    common: set[int] = set(labelset_ids_per_label[0])
    for s in labelset_ids_per_label[1:]:
        common.intersection_update(s)

    if not common:
        raise ValueError(
            "No common LabelSet across all labels. Provide labelset explicitly."
        )
    if len(common) > 1:
        raise ValueError(
            f"More than one common LabelSet found: {sorted(common)}. Provide labelset explicitly."
        )

    only_id = next(iter(common))
    # IMPORTANT: do NOT set name/version to None; omit keys instead (TypedDict safe)
    return {"id": only_id}


def _labels_in_order_from_labelset(
    labelset: Any, annotations: Sequence[Any]
) -> List[Any]:
    """
    Determine ordered label list (column order).

    Priority (same spirit as old):
      1) labelset.labels if provided (explicit order)
      2) else: stable order from first-seen labels in annotations
    """
    ls_labels_any = _get(labelset, "labels", None)
    if isinstance(ls_labels_any, list) and ls_labels_any:
        return cast(List[Any], ls_labels_any)

    ordered: List[Any] = []
    seen: set[int] = set()

    for ann in annotations:
        lbl = _get(ann, "label", None)
        if lbl is None:
            continue
        k = _label_key(lbl)
        if k not in seen:
            seen.add(k)
            ordered.append(lbl)

    if not ordered:
        raise ValueError("Could not determine labels order: no labels found.")
    return ordered


# -----------------------------------------------------------------------------
# Main builder: lx-ai replacement for build_image_multilabel_dataset_from_db()
# -----------------------------------------------------------------------------
def build_image_multilabel_dataset(
    *,
    dataset_uuid: str,
    annotations: Sequence[Any],
    labelset: Optional[Any] = None,
    treat_unlabeled_as_negative: bool = True,
) -> ImageMultilabelDatasetDataDict:
    """
    Build an in-memory multilabel dataset for image classification.

    Input:
      - annotations: list of annotation-like items.
          each annotation needs:
            - frame: must provide id + file_path (+ optional old_examination_id)
            - label: must provide id/name (and label_sets if labelset inference is needed)
            - value: bool

    Output:
      - keys identical to old Django builder:
          image_paths, label_vectors, label_masks, labels, labelset,
          frame_ids, old_examination_ids
    """
    if not annotations:
        raise ValueError(f"dataset_uuid={dataset_uuid!r} has no annotations.")

    # Decide labelset (explicit or inferred)
    if labelset is None:
        labelset = _infer_labelset_from_annotations(annotations)

    labels_in_order: List[Any] = _labels_in_order_from_labelset(labelset, annotations)
    # ------------------------------------------------------------------
    # FILTER LABELS BY labelset.version (MATCH endoreg-db BEHAVIOR)
    # ------------------------------------------------------------------
    labelset_version = _get(labelset, "version", None)
    if labelset_version is not None:
        labels_in_order = [
            lbl
            for lbl in labels_in_order
            if labelset_version in _get(lbl, "labelset_versions", [labelset_version])
        ]
    num_labels = len(labels_in_order)
    if num_labels == 0:
        raise ValueError("LabelSet has no labels (num_labels == 0).")

    # ------------------------------------------------------------
    # DROP LABELS WITH ZERO POSITIVE SAMPLES (MATCH endoreg-db)
    # ------------------------------------------------------------
    label_pos_counts: Dict[int, int] = defaultdict(int)

    for ann in annotations:
        if bool(_get(ann, "value", False)):
            lbl = _get(ann, "label", None)
            if lbl is not None:
                label_pos_counts[_label_key(lbl)] += 1

    labels_in_order = [
        lbl for lbl in labels_in_order if label_pos_counts.get(_label_key(lbl), 0) > 0
    ]

    num_labels = len(labels_in_order)
    if num_labels == 0:
        raise ValueError("No labels with positive samples remain after filtering.")

    # Build label -> column index mapping
    label_index = {_label_key(lbl): i for i, lbl in enumerate(labels_in_order)}

    # Group annotations by frame.id (stable first-seen frame ordering)
    anns_by_frame: Dict[int, List[Any]] = defaultdict(list)

    for ann in annotations:
        lbl = _get(ann, "label", None)
        if lbl is not None:
            _label_key(lbl)  # Reject labels without usable IDs, even if filtered.
        frame = _get(ann, "frame", None)
        frame_id_any = _get(frame, "id", None)
        if not isinstance(frame_id_any, int):
            raise ValueError("Each annotation must have frame.id as int.")
        anns_by_frame[frame_id_any].append(ann)

    # Build dataset arrays (NOTE: image_paths are Paths here, not str => type-safe)
    image_paths: List[Path] = []
    label_vectors: List[List[Optional[int]]] = []
    label_masks: List[List[int]] = []
    frame_ids: List[int] = []
    old_examination_ids: List[Optional[int]] = []

    dataset_ids_per_frame: List[int] = []
    video_ids: List[int] = []
    annotators_per_frame: List[List[Any]] = []

    for frame_id, frame_annotations in anns_by_frame.items():
        frame = _get(frame_annotations[0], "frame")
        frame_ids.append(frame_id)
        old_examination_ids.append(
            cast(Optional[int], _get(frame, "old_examination_id", None))
        )

        file_path = _resolve_training_frame_path(frame)
        image_paths.append(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Image file not found: {file_path}. "
                f"frame_id={frame_id}. "
                "If using materialized frames, check resolved_frame_path. "
                "If using existing frame paths locally, check "
                "FRAME_PATH_REMAP_SOURCE and FRAME_PATH_REMAP_TARGET."
            )

        # Unknown labels remain masked unless the dataset uses closed-world semantics.
        vec: List[Optional[int]] = [
            0 if treat_unlabeled_as_negative else None
        ] * num_labels

        # Fill from annotations on THIS frame
        for ann in frame_annotations:
            lbl = _get(ann, "label", None)
            if lbl is None:
                continue

            idx = label_index.get(_label_key(lbl))
            if idx is None:
                continue

            value = bool(_require(ann, "value"))
            vec[idx] = 1 if value else 0

        dataset_id_raw = _get(frame_annotations[0], "dataset_id", None)
        if not isinstance(dataset_id_raw, int):
            raise ValueError(f"Missing or invalid dataset_id for frame_id={frame_id}")
        dataset_ids_per_frame.append(dataset_id_raw)

        video_id_raw = _get(frame, "video_id", None)
        if not isinstance(video_id_raw, int):
            raise ValueError(f"Missing or invalid video_id for frame_id={frame_id}")
        video_ids.append(video_id_raw)

        annotators_seen = sorted(
            {
                _get(ann, "annotator", None)
                for ann in frame_annotations
                if _get(ann, "annotator", None) is not None
            },
            key=lambda x: str(x),
        )
        annotators_per_frame.append(list(annotators_seen))
        label_vectors.append(vec)
        label_masks.append([int(v is not None) for v in vec])

    ds = ImageMultilabelDataset(
        image_paths=image_paths,  # Paths -> validated and type-safe
        label_vectors=label_vectors,
        label_masks=label_masks,
        labels=labels_in_order,
        labelset=labelset,
        frame_ids=frame_ids,
        old_examination_ids=old_examination_ids,  # optional
        dataset_ids_per_frame=dataset_ids_per_frame,
        video_ids=video_ids,
        annotators_per_frame=annotators_per_frame,
    )
    return ds.to_ddict()


# -----------------------------------------------------------------------------
# Dispatch entry point: lx-ai replacement for old build_dataset_for_training()
# -----------------------------------------------------------------------------
class DatasetRequest(TypedDict, total=False):
    dataset_type: DatasetType
    ai_model_type: AIModelType
    dataset_uuid: str
    annotations: List[Any]
    labelset: Any


def build_dataset_for_training(req: DatasetRequest) -> ImageMultilabelDatasetDataDict:
    """
    High-level entry point like old build_dataset_for_training(dataset).

    Required in req:
      - dataset_type: "image"
      - ai_model_type: "image_multilabel_classification"
      - dataset_uuid: str
      - annotations: list

    Optional:
      - labelset: Any
    """
    dataset_type = req.get("dataset_type")
    ai_model_type = req.get("ai_model_type")

    dataset_uuid_any = req.get("dataset_uuid")
    annotations_any = req.get("annotations")

    if not isinstance(dataset_uuid_any, str) or not dataset_uuid_any:
        raise ValueError("req['dataset_uuid'] must be a non-empty str.")
    if not isinstance(annotations_any, list):
        raise ValueError("req['annotations'] must be a list.")

    dataset_uuid: str = dataset_uuid_any
    annotations: List[Any] = annotations_any  # ✅ no cast needed
    labelset = req.get("labelset")

    if dataset_type == "image" and ai_model_type == "image_multilabel_classification":
        return build_image_multilabel_dataset(
            dataset_uuid=dataset_uuid,
            annotations=annotations,
            labelset=labelset,
        )

    raise NotImplementedError(
        f"No dataset builder implemented for dataset_type={dataset_type!r}, ai_model_type={ai_model_type!r}"
    )
