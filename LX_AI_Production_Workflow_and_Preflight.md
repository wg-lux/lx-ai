# LX-AI PostgreSQL training pipeline

**Preflight checklist & onboarding guide**

> Scope: production prerequisites for PostgreSQL-backed image multilabel training. Example IDs must be replaced with actual production database IDs.

## Quick start checklist

- [ ] Compatible repository versions and dependencies installed.
- [ ] PostgreSQL connection and migrations verified.
- [ ] Dataset membership, labelset and annotation relationships verified.
- [ ] Processed media, approval, content hash and canonical PTS verified.
- [ ] YAML, checkpoint, output paths and split feasibility checked.
- [ ] Training launched and output artifacts verified.

```
lx-ai on  refactor [$!?] is 📦 v0.1.4 via 🐍 v3.12.14 (lx-ai-module) via ❄️  impure (devenv-shell-env)
❯ export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev
export DB_BACKEND=postgresql
export DJANGO_DB_ENGINE=django.db.backends.postgresql
export DEV_DB_ENGINE=django.db.backends.postgresql

export DEV_DB_NAME=endoregDbLocal
export DEV_DB_USER=endoregDbLocal
export DEV_DB_HOST=localhost
export DEV_DB_PORT=5432

export DEV_DB_PASSWORD_FILE=/etc/secrets/vault/SCRT_local_password_maintenance_password
export DJANGO_DB_PASSWORD_FILE="$DEV_DB_PASSWORD_FILE"
export DEV_DB_PASSWORD="$(cat "$DEV_DB_PASSWORD_FILE")"

pg_isready -h localhost -p 5432

python manage.py check

python -u lx_ai/run_training.py 2>&1 | tee training_postgres.log
```
## Contents

1. [Runtime and dependencies](#1-runtime-and-dependency-checks)
2. [Database contract](#2-database-contract-and-relationships)
3. [Media and timeline](#3-media-timeline-and-data-preflight)
4. [Training YAML and environment](#4-training-yaml-and-environment)
5. [Execution and troubleshooting](#5-execution-map-and-failure-checklist)
6. [Complete training workflow](#6-complete-training-workflow)
7. [Integration contracts](#7-integration-contracts)
8. [Production review gates](#8-production-review-gates)

Purpose: verify the PostgreSQL-to-model workflow before launching training. Scope: LX-AI refactor, integrated Endoreg DB, image multilabel classification. Use actual production IDs and paths.

## 1. Runtime and dependency checks

Run diagnostics in the authorized production service environment. Dependency installation and migrations belong to the approved deployment process, not routine training startup.

| Check | Required condition |
| --- | --- |
| Repository | LX-AI refactored implementation (0.2.0b1 or later);; compatible Endoreg DB integration branch, observed commit b4d6bf0b0. Confirm nested checkout and lockfile agree. |
| Python / packages | Python 3.12; uv sync in active devenv environment. Integrated dependency contract: lx-dtypes==0.7.1, lx-ai-core[torch]==0.0.4. Avoid shadowing with obsolete local lx-dtypes workspace. PostgreSQL driver and `libpq/binary` support must work. |
| Django / DB | Production: `lx_ai.settings.settings_prod`. Actual Django connection vendor must match `DB_BACKEND`. PostgreSQL reachable; correct role, database and credential. |
| Storage | `LX_RUNTIME_ROOT` and protected storage resolve correctly. Provision runtime directories through the approved deployment configuration; `validate_runtime_storage_contract`(). Required terminology directory must exist and be writable. |
| Tools / compute | ffmpeg, ffprobe, PyTorch, compatible `CUDA` if requested; adequate disk for generated images, model outputs and registry. CPU supported via device: cpu. |

### Environment setup and diagnostic checks

```bash
git status --short
git -C libs/endoreg-db rev-parse HEAD
uv sync --locked
pg_isready -h "$PGHOST" -p "$PGPORT"  # Set from deployment configuration
python manage.py check
python manage.py migrate --check
python manage.py makemigrations --check --dry-run
python manage.py shell -c "from django.db import connection; print(connection.vendor, connection.settings_dict['NAME'])"
ffmpeg -version; ffprobe -version
```

uv sync --locked changes the environment; Django checks are diagnostic. Back up the target database before applying pending migrations with migrate --noinput. Never fake migrations to conceal schema drift. Do not print credentials.

## 2. Database contract and relationships

Endoreg DB owns the schema. Names below use the `endoreg_db_` prefix for default Django tables; verify actual names using `Model._meta.db_table` and M2M `through._meta.db_table.`

| Model / table suffix | Fields and relationship required for this workflow |
| --- | --- |
| AIDataSet / aidataset | id, name, `dataset_type`=image, `ai_model_type`=`image_multilabel_classification`, `is_active`. Select by `dataset_ids`. `import_identity` is not the `YAML` `dataset_uuid`. |
| `aidataset_image_annotations` | `aidataset_id` → `AIDataSet.id`; `imageclassificationannotation_id` → `ImageClassificationAnnotation.id.` Essential membership; unique pair. |
| ImageClassificationAnnotation / imageclassificationannotation | id, `frame_id` → Frame, `label_id` → Label, value (`True/False`), annotator; `information_source_id` and `model_meta_id` where applicable. Missing row is unknown unless configured otherwise. |
| Frame / frame | id, `video_id` → VideoFile, `frame_number`, `relative_path`, timestamp, `presentation_timestamp`, `is_extracted`. Unique `video/frame_number.` Native PTS must match canonical ordinal. |
| VideoFile / videofile | id, uuid, `center_id`, `joined_dataset_id`, `state_id`, `processed_file`, `processed_video_hash`, `raw_video_hash`, `storage_mode`, streamable paths, fps, `frame_count`, `frame_dir`, meta. Processed artifact must resolve through storage. |
| VideoState / videostate | `anonymization_validated`=True after genuine review; `processing_error`=False. `processed_file_sha256` must agree if populated. Local study server additionally requires `outside_segments_removed`, `ready_for_export` and readiness hash. |
| LabelSet / labelset; Label / label | `LabelSet.id` and version must match `YAML`. `labelset_labels` joins `labelset_id` to `label_id`. `Label.id/name`; repository orders by label ID. Ensure annotated classes overlap. |
| Supporting relations | Center, InformationSource, LabelType; `aidataset_videos` links videos; `aidataset_video_annotations` links LabelVideoSegment. Segment `video_file_id`, `label_id`, `source_id`, `start/end_frame_number` (half-open). Segment state is supporting, not direct training input. |

### Critical join path

```text
AIDataSet
  └── image_annotations (M2M)
      └── ImageClassificationAnnotation
          ├── Frame → VideoFile → processed artifact
          └── Label ← LabelSet.labels (M2M)
```

A `joined_dataset` FK or video membership alone does not populate image annotations.

Select a dataset with explicit image annotation membership and a labelset whose classes match the intended training task.

## 3. Media, timeline and data preflight

### Artifact integrity and exact coordinates

Store the processed video as a storage-relative reference in `VideoFile.processed_file`; the physical artifact must be accessible on the execution host. Its actual SHA-256 must equal `processed_video_hash`. Reject lost media, unreviewed anonymization and inconsistent approval hashes. Production uses its configured encrypted storage and authorized key files; never bypass the export policy.

`VideoFile.meta` must contain `source_timeline` (VideoSourceTimelineEvidence: `pts_v1`, processed artifact identity, source `probe/time` base, `ffprobe_pts`, `persisted_at`, `first/end` seconds) and an unambiguous canonical sequence in `canonical_timeline_history` or supported verified provenance. `Frame.presentation_timestamp` is an integer native tick; timestamp = tick × `time_base_num` / `time_base_den`. Full logical frame coverage is required by reconciliation; physical JPEGs need not exist before materialization.

### Read-only ORM preflight (replace example IDs)

```bash
python manage.py shell <<'PY'
from endoreg_db.models import AIDataSet, LabelSet
from endoreg_db.schemas.persisted_json import VideoFileMetaPayload
from endoreg_db.services.video_files.timestamp_backfill import (
    has_reconciled_video_timeline)
d = AIDataSet.objects.get(pk=2)
ls = LabelSet.objects.get(pk=2, version=2)
a = d.get_image_annotations_queryset()
assert a.exists() and ls.labels.exists()
assert a.filter(label_id__in=ls.labels.values("pk"), value=True).exists()
print("Annotations", a.count(), "labels", list(ls.labels.values_list("name", flat=True)))
from endoreg_db.models import VideoFile
for v in VideoFile.objects.filter(pk__in=a.values("frame__video_id")):
    assert v.processed_file and v.processed_video_hash
    assert v.state and v.state.anonymization_validated
    assert not v.state.processing_error
    payload = VideoFileMetaPayload.model_validate(v.meta or {})
    assert has_reconciled_video_timeline(v, payload)
    print(v.pk, v.frames.count(), v.processed_file.name)
print("Distinct videos", a.values("frame__video_id").distinct().count())
PY
```

This is a structural check, not a full content or coordinate audit. Also run `assert_video_media_export_ready` and `artifact_frame_timeline` with the authorized storage path, then `validate_frame_timeline_coordinate` for each requested frame. Do not mark approvals merely to pass preflight.

## 4. Training YAML and environment

File: `lx_ai/ai_model_config/train_sandbox_postgres.yaml.` `TRAINING_CONFIG_PATH` can override it. The example illustrates configuration syntax. Replace the dataset and labelset IDs with verified production values and ensure sufficient independent videos for all required splits.

```yaml
dataset_uuid: production_training_run
data_source: postgres
dataset_ids: [2]
labelset_id: 2
labelset_version_to_train: 2
treat_unlabeled_as_negative: false
base_dir: $DATA_DIR
training_root: $TRAINING_ROOT
checkpoints_dir: $CHECKPOINTS_DIR
runs_dir: $RUNS_DIR
backbone_name: gastro_rn50
backbone_checkpoint: $BACKBONE_CHECKPOINT
freeze_backbone: true
num_epochs: 30
batch_size: 8
lr_head: 0.001
lr_backbone: 0.0001
gamma_focal: 2.0
alpha_focal: 0.25
use_scheduler: true
warmup_epochs: 3
min_lr: 1.0e-6
device: auto
random_seed: 42
bucket_policy:
  num_buckets: 5
  validation_buckets: [3]
  test_buckets: [4]
save_bucket_snapshot: true
temporal_sampling:
  enabled: true
  max_frames_per_sequence: 10
  min_distance_frames: 50
  sequence_gap_frames: 250
  split_on_label_change: true
  rare_label_aware: true
frame_materialization:
  enabled: true
  output_root: $FRAME_MATERIALIZATION_OUTPUT_ROOT
  fps: 50.0
  ext: jpg
  overwrite: false
```

### Configuration semantics

`dataset_uuid` is a run identifier in the PostgreSQL path; `dataset_ids` selects database PKs. `treat_unlabeled_as_negative: false` masks unknown labels; positive-only data cannot support meaningful negative-class metrics. Sampling distances are frame counts, not seconds. Materialization fps is a legacy parameter; native PTS extraction must not resample the video. Set overwrite=true only when deliberately regenerating outputs.

### Environment variables and checkpoint

Set `DATA_DIR`, `TRAINING_ROOT`, `CHECKPOINTS_DIR`, `RUNS_DIR`, `BUCKET_SNAPSHOT_DIR`, `FRAME_MATERIALIZATION_OUTPUT_ROOT` and `BACKBONE_CHECKPOINT` to valid paths. GastroNet requires the `RN50_GastroNet-1M_DINOv1.pth` checkpoint. Set `DB_BACKEND=postgresql` and `DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_prod` through the service environment. Configure the production database host, port, name, user and credential source through the deployment configuration. Use the authorized `DJANGO_DB_PASSWORD_FILE` and encryption key configuration where required. Never commit secrets.

## 5. Execution map and failure checklist

| Stage / source path (under `lx_ai`/) | Function / preflight gate |
| --- | --- |
| `run_training.py`; `ai_model_config/config.py` | `main()`; `TrainingConfig.from_yaml_file`(); `utils/path_diagnostics.py`: `validate_runtime_paths_for_training`(). |
| `integrations/endoreg_db/database`/ | `repository_factory.get_database_repository`(); `django_repository.get_annotations`(), `get_labelset`(). ORM schema and memberships valid. |
| `utils/data_loader_for_model_input.py` | `build_dataset_for_training`(); `utils/temporal_frame_sampler.py`: `sample_annotations_temporally`(); materialization occurs before labelset filtering. |
| `utils/frame_materializer.py`; `integrations/endoreg_db/media/legacy_bridge.py` | `ensure_training_frames_available`(); `materialize_frames_for_lxai_annotations`(). Endoreg DB `export_policy.assert_video_media_export_ready`(); `export_frames_with_labels._extract_and_move_transcoded_frames`(); `frame_coordinates.artifact_frame_timeline`(), `validate_frame_timeline_coordinate`(). |
| `ai_model_split`/; `ai_model_training/trainer_gastronet_multilabel.py` | `assign_buckets_with_persistent_video_registry`(); `verify_bucket_integrity`(), `verify_split_disjointness`(); `train_gastronet_multilabel`(). Model .pth and `_meta.json` in `runs_dir`. |

### Known failures and actions

| Observed / anticipated failure | Action before rerun |
| --- | --- |
| Missing `lx_ai_core` / `reference_metadata`; old `video_hash` | Align dependency versions and migrations; do not patch database columns ad hoc. |
| Missing terminology; DB backend mismatch; authentication | Initialize approved runtime directories; align settings and backend; use correct existing credential. |
| Labelset missing / no annotations | Check actual `ID/version` and M2M membership, not `dataset_uuid`. |
| Private readiness import; missing `processed_file` / approval | Use public `assert_video_media_export_ready`; register real artifact; obtain genuine review. |
| Master key / invalid key permissions | Verify the configured encrypted storage and authorized key file ownership, permissions and service access. Never bypass key or export policy checks. |
| No `pts_v1` evidence / conflicting ticks | Use canonical metadata and native coordinates. Production conflicts require proper provenance reconciliation; never overwrite existing coordinates merely to pass validation. |
| Empty splits / positive-only data | Use sufficient independent videos and label support in each role. One video cannot populate three disjoint video roles. Preserve registry at `TRAINING_ROOT/bucket_registry/video_bucket_registry.json`; do not silently reset it. |

### Launch and monitor

```bash
python -u lx_ai/run_training.py 2>&1 | tee training_postgres.log
# Separate terminal:
tail -n 100 -F training_postgres.log
```

Acceptance: generated JPEGs resolve for all sampled annotations; disjoint nonempty splits for a production evaluation run; training completes and model + metadata exist. The trainer itself permits absent validation/test splits, so completion alone is insufficient. End-to-end completion not yet reported. Celery broker warning affects asynchronous workflows, not demonstrated as a blocker for this synchronous entry point.

### Verification scope

Source scope: supplied `refactor/prototype` and integrated Endoreg DB archives, current-changes diff, four timeline source files and conversation execution logs. Latest local edits after the archive were not independently inspected; production end-to-end execution has not been verified.


## 6. Complete training workflow

Scope: the synchronous PostgreSQL image multilabel training entry point, from process startup to saved model. This is not a description of upstream clinical ingestion or downstream model deployment.

```mermaid
flowchart TD
    A[Select settings and initialize Django] --> B[Load YAML and validate paths]
    B --> C[ORM repository: retrieve dataset annotations]
    C --> D[Temporal sampling per dataset]
    D --> E[Resolve and verify processed video]
    E --> F[Validate native PTS and materialize frames]
    F --> G[Retrieve versioned labelset]
    G --> H[Build image paths, targets and masks]
    H --> I[Persistent video bucket allocation]
    I --> J[Integrity checks and split indices]
    J --> K[Reports, dataset specs and loaders]
    K --> L[Backbone, classifier, optimizer and loss]
    L --> M[Train and validate each epoch]
    M --> N[Restore selected model and test]
    N --> O[Save model weights and metadata]
```

Paths in the following tables are relative to `lx_ai/` unless explicitly prefixed with `endoreg_db/`.

### 6.1 Startup, data acquisition and media

| Step | What happens | Output / gate | Source |
| --- | --- | --- | --- |
| 1. Bootstrap | Explicit Django settings take precedence; otherwise `DJANGO_ENV` selects settings. `django.setup()` loads models and app startup checks. | Active database and runtime storage contract | `run_training.py` |
| 2. Configuration | Resolve `TRAINING_CONFIG_PATH`, parse `TrainingConfig`, expand configured paths and validate runtime prerequisites. | Validated config; checkpoint and output paths | `ai_model_config/config.py`, `utils/path_diagnostics.py` |
| 3. Repository | Check actual Django vendor against `DB_BACKEND`; return `DjangoORMRepository`. | Database interface, not a separate raw SQL connection | `integrations/endoreg_db/database/repository_factory.py` |
| 4. Retrieve annotations | For each `dataset_ids` entry, query explicit image annotation membership, join frame, video and label, map to DTOs. Missing dataset returns an empty list. | Annotation DTOs with database identities | `database/django_repository.py`, `database/mappers.py` under integration directory |
| 5. Sample temporally | Group annotations by frame and video, order by frame number, split on gaps and optionally positive-label changes. Prefer rare positive labels and multilabel frames when selecting from long sequences. | Selected frames with their associated annotations | `utils/temporal_frame_sampler.py` |
| 6. Materialize | Pass selected annotation IDs to media adapter; resolve owning video and group frame PKs by video. | Annotation-ID-to-image-path mapping | `utils/frame_materializer.py`, `integrations/endoreg_db/media/frame_materializer.py`, `legacy_bridge.py` |
| 7. Validate media | Enforce Endoreg DB export readiness, resolve protected processed artifact, authenticate content hash, obtain scoped plaintext access when needed. | Approved, verified video source | `endoreg_db/services/media/export_policy.py`; integration media bridge |
| 8. Extract frames | Endoreg DB resolves canonical timeline and checks exact native PTS for requested frame ordinals. FFmpeg extracts requested frames; bridge returns paths using frame PK filenames. | `<output_root>/video_<video_id>/frame_<frame_id>.jpg` (or configured extension) | `endoreg_db/export/frames/export_frames_with_labels.py`, `services/video_files/frame_coordinates.py` |
| 9. Resolve paths | Require a returned path for every selected annotation; attach `frame.resolved_frame_path`. Do not silently remap missing annotation IDs. | Materialized annotation DTOs | `utils/frame_materializer.py` |

Sampling and materialization happen **per dataset, before labelset filtering**. A short sequence at or below the maximum size is returned intact; the minimum-distance setting is not a universal guarantee. `fps` is a legacy materialization argument, not permission to change native PTS. With `overwrite: false`, existing outputs may be reused; verify their provenance when reusing an output directory.

### 6.2 Dataset construction and leakage control

| Step | What happens | Output / gate | Source |
| --- | --- | --- | --- |
| 10. Labelset | Query exact ID and version; order labels by database ID, not name. Reject absent or empty labelset. | `LabelSetDTO` | `integrations/endoreg_db/database/django_repository.py` |
| 11. Label space | Filter annotations against labelset; retain labels with positive support. Reject empty annotation input or no remaining positive classes. | Ordered effective classes | `utils/data_loader_for_model_training.py` |
| 12. Frame samples | Group by frame PK, prefer resolved materialized path, validate image availability, construct aligned vectors, masks and identity arrays. | One sample per retained frame | `build_image_multilabel_dataset()` |
| 13. Allocate buckets | Summarize each video by frame counts and label support. Reuse existing registry assignments; assign new videos hardest-first using multi-objective candidate scoring. | Persistent video-to-bucket mapping | `ai_model_split/video_bucket_allocator.py`, `video_bucket_registry.py` |
| 14. Split | Map buckets to train/validation/test roles using YAML policy; remaining buckets are training buckets. Check frame, examination and video bucket integrity and disjoint split indices. | Fixed indices for this run | `utils/data_loader_for_model_input.py`, `ai_model_split/bucket_integrity_checker.py` |
| 15. Diagnostics | Trainer applies labelset-version filtering, logs dataset and per-video label support, optionally writes bucket snapshot, applies unknown-label semantics and writes data validation reports. | Reports and aligned final targets | `ai_model_training/trainer_gastronet_multilabel.py`, `training/bucket_snapshot.py` |

The allocator distinguishes `closed_world`, `partial_with_negatives` and `positives_only`. It balances available support, not guaranteed class coverage in every split. Registry keys are video IDs; preserve the registry for the same database identity namespace. Do not share it across unrelated databases or change bucket count without an approved split migration.

Target example for three classes:

| Label | Positive | Explicit negative | Unannotated |
| --- | --- | --- | --- |
| Target (`false` mode) | 1 | 0 | `None` |
| Mask (`false` mode) | 1 | 1 | 0 |
| Target (`true` mode) | 1 | 0 | 0 |
| Mask (`true` mode) | 1 | 1 | 1 |

`true` is appropriate only for a dataset whose missing labels genuinely mean negative. Unknowns become numerical zeros in PyTorch tensors but remain excluded by mask in partial-label mode.

### 6.3 Training, evaluation and persistence

| Step | What happens | Output / gate | Source |
| --- | --- | --- | --- |
| 16. Dataset spec | Validate image paths, aligned vectors/masks and dimensions. Build train and optional validation/test subsets from fixed indices. | `MultiLabelDatasetSpec`, `EndoMultiLabelDataset` | `ai_model_dataset/dataset.py` |
| 17. Preprocessing | Load RGB image, resize to 224 × 224, scale to [0,1], convert to CHW tensor and apply ImageNet mean/std normalization. | Image, target and mask tensors | `EndoMultiLabelDataset._load_image()` |
| 18. Loaders/device | Training loader shuffles; evaluation loaders do not. Current trainer uses four workers and pinned memory. `auto` selects CUDA if available, otherwise CPU. | Batches on selected device | `trainer_gastronet_multilabel.py` |
| 19. Model | Build configured backbone (GastroNet ResNet50 for example), load checkpoint and attach multilabel classifier; freeze backbone when configured. | One logit per effective class | `ai_model/model_backbones.py` |
| 20. Optimization | Compute class weights, create AdamW head/backbone parameter groups with separate LRs; optional warmup and cosine scheduler. | Optimizer, scheduler, masked focal loss | `ai_model/losses.py`, trainer |
| 21. Train epoch | Forward pass, masked focal loss, backward pass, optimizer step; aggregate training loss. | Updated model weights and loss history | Trainer |
| 22. Validate | Evaluate without gradient updates. Use threshold 0.5 for classification metrics; positives-only mode reports positive recall/probability when negatives are absent. | Validation loss and metrics | `ai_model_matrics/metrics.py`, trainer |
| 23. Select model | Track best validation F1 when standard metrics exist; use lowest validation loss for positives-only validation. Restore selected state, or last epoch when no validation. | Selected model | Trainer |
| 24. Test | Evaluate selected model on test indices if present; standard or positives-only metrics according to known negative support. | Final test loss and metrics | Trainer |
| 25. Save | Write model `state_dict` and metadata JSON; return model path, metadata path and history. Entry point prints `TRAINING COMPLETE`. | Model artifacts on disk | Trainer, `run_training.py` |

### 6.4 Output contract

| Artifact | Location / meaning |
| --- | --- |
| Generated images | `FRAME_MATERIALIZATION_OUTPUT_ROOT/video_<video_id>/frame_<frame_id>.<ext>` |
| Persistent assignments | `TRAINING_ROOT/bucket_registry/video_bucket_registry.json` |
| Optional split snapshot | Timestamped directory under `BUCKET_SNAPSHOT_DIR`: all assignments, train/validation/test bucket lists and run metadata JSON |
| Dataset validation reports | `RUNS_DIR/dataset_<dataset_uuid>_reports/`: JSON and label/examination CSV reports |
| Model weights | `RUNS_DIR/dataset_<dataset_uuid>_<backbone_name>_v<labelset_version>_multilabel.pth` |
| Model metadata | Same basename with `_meta.json`: config, labelset, effective label names and original indices, history, final standard test metrics, bucket policy and sizes |

Use a unique run identifier to avoid overwriting model/report files. The entry point does not automatically publish a model to a production model registry or deploy inference. Those are separate workflows.

## 7. Integration contracts

The refactor separates LX-AI training logic from Endoreg DB access. The following interfaces are defined in `lx_ai/integrations/endoreg_db/contracts.py`.

| Contract | Signature / result | Responsibility |
| --- | --- | --- |
| `DatasetRepository` | `get_annotations(dataset_id: int) -> list[AnnotationDTO]` | Explicit dataset membership retrieval |
| `LabelSetRepository` | `get_labelset(labelset_id: int, labelset_version: int) -> LabelSetDTO` | Exact version and stable label ordering |
| `DatabaseRepository` | Combines both repository protocols | Common training-facing database boundary |
| `FrameMaterializer` | `materialize_frames(*, annotation_ids, output_root, fps, ext='jpg', quality=2, overwrite=False) -> dict[int, str]` | Annotation identity to materialized image path |
| `ProcessedVideoProvider` | `plaintext_processed_video_path(video) -> AbstractContextManager[Path]` | Scoped access to readable video, including cleanup of temporary plaintext |

Concrete implementations: `DjangoORMRepository` and `EndoRegDBMediaAdapter`. The protocols are structural interfaces, not runtime schema validation by themselves. Endoreg DB remains responsible for ORM schema, protected storage and media policy.

### 7.1 DTO boundary

Defined in `lx_ai/integrations/endoreg_db/dto.py` and normalized by `database/mappers.py`.

| DTO | Fields |
| --- | --- |
| `AnnotationDTO` | `dataset_id`, `annotation_id`, `frame`, `label`, `value`, `annotator`; optional legacy `annotation` dictionary |
| `FrameDTO` | `id`, `relative_path`, `frame_number`, `timestamp`, `file_path`, `frame_dir`, `old_examination_id`, `video_id`, `video_uuid`, `processed_file`, `video_fps`; optional `resolved_frame_path` |
| `LabelDTO` | `id`, `name` |
| `LabelSetDTO` | `id`, `version`, `labels` |

`FrameDTO` does not expose native `presentation_timestamp` in the reviewed snapshot. Exact PTS validation happens in Endoreg DB using the annotation/frame database identity, not by reconstructing ticks from DTO seconds or FPS. Frame PK and frame ordinal are different identities and must never be interchanged.

### 7.2 Canonical media and timeline contract

| Contract | Required invariant |
| --- | --- |
| Processed artifact | Storage reference resolves to the approved artifact; verified content digest equals published `processed_video_hash`. |
| `VideoSourceTimelineEvidence` | Version `pts_v1`; source probe; artifact kind and content hash; timestamp mapping; timeline bounds. |
| `CanonicalFrameTimeline` | Exact ordered native PTS sequence, time base and content identity. |
| `CanonicalTimelineHistoryEntry` | Before/after canonical timelines tied to the artifact generation; no invented transformation ancestry. |
| `Frame` coordinates | Frame ordinal in range, exact tick matches canonical sequence, seconds consistent with rational time base. |
| Reconciliation | Complete logical frame coverage and coordinates; existing recovery rejects conflicting non-null timestamps. |
| Export readiness | Genuine anonymization approval, no processing error, available media, integrity checks and role-specific readiness requirements. |

Relevant Endoreg DB functions: `assert_video_media_export_ready`, `verified_video_source_hash`, `artifact_frame_timeline`, `validate_frame_timeline_coordinate`, `backfill_missing_video_timestamps`. Recovery is not a routine training operation. Production discrepancies must be investigated through the approved media/provenance workflow.

### 7.3 Dataset and split contracts

- All per-sample arrays (paths, frame IDs, video IDs, dataset IDs, vectors and masks) must align.
- Label order and output dimension must remain consistent through training and inference.
- Unknown target and mask semantics must be preserved through preprocessing and loss.
- Every video belongs to one bucket; frame and examination integrity checks must also pass.
- Split indices must be disjoint; nonempty evaluation splits and class support are additional production acceptance gates.
- Model output is a state dictionary plus metadata, not a self-contained deployed service.

## 8. Production review gates

These are review findings from the supplied source, not instructions to weaken validation or unverified claims of fixes.

| Finding | Production action |
| --- | --- |
| Archived bridge imports obsolete private readiness symbol | Verify deployed bridge uses public `assert_video_media_export_ready`; the correction was discussed/applied locally but latest checkout was not supplied. |
| Class weights are computed from `full_ds` (all splits) | Review evaluation leakage; training-only class weights are preferable for unbiased evaluation. Not changed here. |
| Validation and test loaders are optional | Require nonempty independent splits for production acceptance even if the trainer can finish without them. |
| Multiple annotations for the same frame/label are assigned into one vector | Review conflicting annotator values before training; do not assume consensus aggregation. |
| Short temporal sequences bypass spacing selection | Verify sampling policy against intended redundancy control. |
| Config logs a random seed | Do not claim deterministic training without verifying actual RNG initialization and backend settings. |
| Model metadata stores standard final test metrics | In positives-only mode standard metrics can be null; preserve console/report evidence and review reporting completeness. |
| Persistent registry and output filenames are shared state | Coordinate concurrent runs, isolate database namespaces and avoid accidental artifact overwrite. |

**Verification boundary:** the workflow above is source-traced from the supplied refactor archive, its supplied diff and the four current Endoreg DB timeline source files. The latest local bridge/settings/sampler edits and end-to-end production execution have not been independently verified. This document covers the training entry point, not every unrelated repository service or upstream/downstream clinical workflow. No application code or database was changed while producing this document.
