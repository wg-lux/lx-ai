# LX-AI — PostgreSQL training, production workflow and preflight

**Complete developer and operator handbook | prototype 0.1.5, integrated refactor | Review: 17 December 2026**

This guide follows the current LX-AI source archive, the earlier production guide, the conversation's integration and release history, the successful PostgreSQL development training log of 17 December 2026, and the maintainer’s confirmation of successful production and multi-dataset/multi-video validation. It covers the synchronous multi-label gastroenterology image-classification pipeline, from installation and database preparation through exact frame extraction, bucket allocation, model training, validation, saved artifacts, tests and troubleshooting.

> **Status: Validated in development and production.** LX-AI prototype 0.1.5 incorporates the refactored Endoreg DB integration. The project maintainer confirms that the validation checks and tests have passed, including production execution and training with multiple datasets containing multiple videos. The detailed single-video development log in section 11 is one illustrative run, not the limit of system capability or the complete production validation record.

## Contents

1. [Release history, architecture and compatibility](#1-release-history-architecture-and-compatibility)
2. [Start here: prerequisites and runtime paths](#2-start-here-prerequisites-and-runtime-paths)
3. [Development and production startup](#3-development-and-production-startup)
4. [Database tables, relations and preflight](#4-database-tables-relations-and-preflight)
5. [Media, encryption, timestamps and frame extraction](#5-media-encryption-timestamps-and-frame-extraction)
6. [Complete YAML configuration](#6-complete-yaml-configuration)
7. [End-to-end execution and integration contracts](#7-end-to-end-execution-and-integration-contracts)
8. [Label semantics, sampling and model training](#8-label-semantics-sampling-and-model-training)
9. [Persistent bucket registry and split snapshots](#9-persistent-bucket-registry-and-split-snapshots)
10. [Output paths, artifacts and inspection](#10-output-paths-artifacts-and-inspection)
11. [Validated execution and example development run](#11-validated-execution-and-example-development-run)
12. [Source-file responsibilities](#12-source-file-responsibilities)
13. [Testing, coverage and regression contracts](#13-testing-coverage-and-regression-contracts)
14. [Troubleshooting and deployment review](#14-troubleshooting-and-deployment-review)
15. [Release and maintenance checklist](#15-release-and-maintenance-checklist)

## 1. Release history, architecture and compatibility

| Release / commit | Meaning |
| --- | --- |
| [LX-AI 0.1.4](https://pypi.org/project/lx-ai-module/0.1.4/) | Historical prototype, before the integration refactor. |
| [LX-AI 0.2.0b1](https://pypi.org/project/lx-ai-module/0.2.0b1/) | Refactor beta; release tag v0.2.0b1 at 4ecaac4. |
| [LX-AI 0.1.5](https://pypi.org/project/lx-ai-module/0.1.5/) | Prototype with refactor incorporated, versioned separately as a stable release. Upload succeeded in the supplied transcript. |
| LX-AI 33ea505 | Fast-forward merge placed prototype and refactor at the same commit at that point. |
| LX-AI a81d029 | Prototype 0.1.5 release preparation, after integrated documentation. |
| Endoreg DB b4d6bf0b0 | Earlier integration branch with streamed extraction and other improvements. |
| Endoreg DB 888fabfd413a99500b0331e5eaf390beec37a290 | Merge of the integration branch into the then-current prototype, ancestry and push verified in transcript. Resolved both extraction APIs; merge is not a functional-test guarantee. |
| Endoreg DB a687632dd | Later prototype checkout reported as 1.9.9. Newer dependency and API requirements caused compatibility errors. |

A plain installation uses the latest eligible stable version at resolution time, not necessarily the newest prerelease. Pin the version for reproducibility:

```bash
python -m pip install "lx-ai-module==0.1.5"
# Or, separately, to evaluate the historical beta:
python -m pip install "lx-ai-module==0.2.0b1"
```

These are alternative releases of the same distribution, not two packages installed simultaneously. For development, prefer the existing compatible repository environment; do not install over a working editable setup without checking requirements.

### 1.1 System ownership

```text
LX-AI
  ├─ TrainingConfig: data selection, hyperparameters, sampling and splitting
  ├─ Repository contracts / DTOs → Endoreg DB Django ORM
  ├─ Frame materializer → Endoreg DB media policy, canonical timeline, FFmpeg
  ├─ Dataset vectors / masks → persisted video bucket registry
  └─ PyTorch trainer → validation reports, trained state_dict, metadata
Endoreg DB
  ├─ Dataset membership, labelsets, Frame and VideoFile
  ├─ Media approval, content integrity, native frame identity
  └─ Protected storage and encryption
lx-dtypes
  └─ Shared typed contracts required by the compatible Endoreg DB release
```

LX-AI supports multi-dataset and multi-video training, multiple YAML-selectable model backbones, configurable unknown-label semantics, temporal sampling, native PTS-first extraction with compatible legacy fallback, persistent video bucketing, and independent validation/test evaluation. The refactor replaces training-owned database connection/query logic with a modular ORM repository. It isolates database and media access behind protocols; keeps legacy compatibility modules; avoids copying complete video timeline JSON into every annotation query; preserves zero-based frame numbers; and uses Endoreg DB extraction with an explicitly restricted development-only plaintext exception.

### 1.2 Dependency truth — important before updating anything

| Item | Reviewed LX-AI archive | Relevant later Endoreg DB checkout reported in conversation |
| --- | --- | --- |
| LX-AI | 0.1.5 | unchanged |
| Python | 3.12 | 3.12 |
| torch | 2.5.1 | requires 2.11.0 |
| torchvision | 0.20.1 | verify corresponding compatible build |
| lx-dtypes | 0.7.1 | requires 0.9.2 |
| Endoreg DB | editable workspace at libs/endoreg-db; archived lock refers to 1.8.9 | 1.9.9 |
| lx-ai-core | transitive lock entry 0.0.4 with torch extra | verify current requirements |

These entries describe historical dependency combinations, not a recommendation to mix incompatible versions. The earlier failed `uv add lx-dtypes==0.9.2 --no-sync` illustrates why updates must resolve Torch, torchvision, Django and lx-dtypes together. The working development and production environments have since been validated by the maintainer. Preserve the versions in each working environment, and capture the installed versions and commit IDs when reproducing or upgrading a deployment.

Run the following inside the intended existing LX-AI environment. Nothing here updates the lockfile or checks out a different branch.

```bash
git branch --show-current
git status --short
git log -1 --oneline
git submodule status
git -C libs/endoreg-db log -1 --oneline
git -C libs/lx-data-models log -1 --oneline
grep -nE 'version =|lx-dtypes|endoreg-db|torch|torchvision' pyproject.toml
grep -nE 'version =|lx-dtypes|torch|torchvision' libs/endoreg-db/pyproject.toml
python - <<'PY'
import sys
from importlib.metadata import version, PackageNotFoundError
from importlib.util import find_spec
print("Python:", sys.executable, sys.version)
for package in ("lx-ai-module", "endoreg-db", "lx-dtypes", "lx-ai-core",
                "Django", "torch", "torchvision", "psycopg"):
    try:
        print(package, version(package))
    except PackageNotFoundError:
        print(package, "not installed")
for module in ("lx_ai", "endoreg_db", "lx_dtypes"):
    spec = find_spec(module)
    print(module, spec.origin if spec else "missing")
PY
python -m pip check
uv lock --check
```

The source import path and package metadata can differ with editable installations. Compare both. An older installed distribution can shadow a newer checkout, or vice versa. A new Endoreg DB release must be evaluated against all LX-AI constraints, including CUDA/Torch/torchvision, lx-dtypes, Django and media APIs. Resolve incompatible pins deliberately in a separate integration environment and run the entire regression suite. Only use `uv sync --locked` once an approved compatible lock and checkout have been established; it changes the environment. Avoid `--frozen` as a workaround for incompatibility. Do not automatically switch, reset, upgrade, stage or publish the dependency repositories.

## 2. Start here: prerequisites and runtime paths

### 2.1 Checklist before running

- [ ] Correct LX-AI checkout (the refactored prototype), compatible dependency versions and active Python environment.
- [ ] PostgreSQL installed/reachable; authorized credentials; correct schema and migration state.
- [ ] Correct Endoreg DB runtime directories, terminology, approved processed video and native PTS metadata.
- [ ] Actual dataset IDs, explicit image annotation membership, correct labelset ID/version and positive support.
- [ ] Readable trusted backbone checkpoint, FFmpeg and ffprobe installed, adequate disk and CPU/GPU.
- [ ] Training YAML reviewed, separate output namespace for the database, registry preserved, split feasibility checked.
- [ ] Production keys and protected storage configured if required. Do not use the development plaintext exception.
- [ ] Log destination restricted to authorized users; logs can contain database IDs and internal paths.

### 2.2 Repository and environment

```text
lx-ai/                             ← repository root; run commands here
├── pyproject.toml                 ← package/dependency/build/test configuration
├── uv.lock                        ← resolved dependency lock
├── devenv.nix, devenv.yaml         ← development shell
├── secretspec.toml                ← environment/secret declarations
├── manage.py, config/             ← source checkout Django entry point
├── libs/
│   ├── endoreg-db/                ← editable dependency, not owned by LX-AI
│   └── lx-data-models/            ← local shared-contract repository if present
├── lx_ai/
│   ├── run_training.py
│   ├── settings/
│   ├── integrations/endoreg_db/
│   ├── ai_model_config/train_sandbox_postgres.yaml
│   ├── ai_model_dataset/, ai_model_split/, ai_model_training/
│   ├── ai_model/, ai_model_matrics/, data_validation/, training/, utils/
│   └── scripts/
├── scripts/                       ← developer inspection/preparation utilities
├── tests/
├── README.md
└── LX_AI_Production_Workflow_and_Preflight.md
```

Start from your actual checkout, not from inside `libs/endoreg-db` or `tests`:

```bash
cd "<LX_AI_REPOSITORY_ROOT>"
# Only if this is the approved compatible devenv configuration:
devenv shell
# If already in the working development shell, do not recreate or sync it unnecessarily.
which python
python --version
ffmpeg -version
ffprobe -version
```

The current source settings do not automatically load a .env file on every invocation. Use the existing devenv/secretspec/approved service configuration or explicitly export the environment before launching. Different settings consume different namespaces; do not assume setting one variable automatically sets the other aliases. Values below are examples; substitute actual paths in the deployment. No real credentials or secret filesystem locations belong in documentation or Git.

### 2.3 Runtime directory variables (before the run)

The sample Bash configuration builds paths from the current repository directory. If defining them in a dotenv file that does not expand variables reliably, use complete resolved paths instead. Production must use its service-managed paths rather than creating storage in the source checkout.

```bash
export HOME_DIR="$HOME"
export WORKING_DIR="$PWD"
export DATA_DIR="$WORKING_DIR/data"
export CONF_DIR="$WORKING_DIR/conf"
export STORAGE_DIR="$DATA_DIR/storage"
export FRAME_DIR="$DATA_DIR/frames"
export FRAME_MATERIALIZATION_OUTPUT_ROOT="$FRAME_DIR/generated"
export TRAINING_ROOT="$DATA_DIR/model_training"
export CHECKPOINTS_DIR="$TRAINING_ROOT/checkpoints"
export RUNS_DIR="$TRAINING_ROOT/runs"
export BUCKET_SNAPSHOT_DIR="$TRAINING_ROOT/buckets"
export BACKBONE_CHECKPOINT="$CHECKPOINTS_DIR/RN50_GastroNet-1M_DINOv1.pth"
export TRAINING_CONFIG_PATH="$WORKING_DIR/lx_ai/ai_model_config/train_sandbox_postgres.yaml"
```

| Variable / derived path | Purpose and prerequisite |
| --- | --- |
| HOME_DIR, WORKING_DIR | Execution user's home and source checkout, respectively. |
| DATA_DIR, CONF_DIR | Data and configuration roots. Configuration directory may contain restricted secrets; never publish it. |
| DJANGO_DATA_DIR, DJANGO_CONF_DIR, DJANGO_FRAME_DIR | Django AppConfig prefix aliases. Verify consistency with the plain variables above. Base settings may show different raw versus resolved values; active settings are authoritative. |
| STORAGE_DIR | Processed/protected artifact storage root, not generated frame output. |
| FRAME_DIR | Canonical LX-AI frame base. Development base settings derive it from data/frames. |
| FRAME_MATERIALIZATION_OUTPUT_ROOT | Generated image base. Must match YAML when materialization is enabled. |
| TRAINING_ROOT | Persistent training storage; bucket registry is beneath it. |
| CHECKPOINTS_DIR, BACKBONE_CHECKPOINT | Existing model checkpoint directory and trusted checkpoint file. |
| RUNS_DIR, BUCKET_SNAPSHOT_DIR | Writable output/report and snapshot roots. Current diagnostics may require the snapshot path even if snapshots are disabled. |
| TRAINING_CONFIG_PATH | Exact YAML to load. Absolute path avoids working-directory ambiguity. |
| LX_RUNTIME_ROOT | Endoreg DB runtime boundary; use the approved dependency runtime layout, not an arbitrary synonym for DATA_DIR. |
| LX_ANNOTATE_DATA_DIR, LX_ANNOTATE_ENCRYPTED_DATA_DIR | Endoreg DB storage configuration where required by installed version/deployment. |
| PROTECTED_MEDIA_ROOT, MEDIA_ROOT | Protected media resolution; prod settings choose MEDIA_ROOT, then PROTECTED_MEDIA_ROOT, then STORAGE_DIR. Verify actual active values. |
| ENDOREG_DB_PLAINTEXT_TMP_DIR | Approved, restricted temporary plaintext materialization location when needed. |
| LEGACY_IMAGE_DIR, LEGACY_JSONL_PATH | Optional legacy JSONL inputs, not required for PostgreSQL training. |
| CSV_DIR | Optional CSV import input. |
| SQLITE_DB_PATH | Legacy/local SQLite path; not active when the Django vendor is PostgreSQL. |
| FRAME_PATH_REMAP_SOURCE / TARGET | Optional old-service frame prefix and local mirrored frame prefix. Only appropriate for existing images; resolved materialized paths take priority. |
| DJANGO_SECRET_KEY | Deployment secret if required by settings. Never print it. |
| CELERY_BROKER_URL | Required for enabled asynchronous jobs, not demonstrated necessary for direct synchronous training. |

Create only directories owned by the development workflow, not production paths or input video files:

```bash
mkdir -p "$DATA_DIR" "$CONF_DIR" "$FRAME_DIR" \
    "$FRAME_MATERIALIZATION_OUTPUT_ROOT" "$CHECKPOINTS_DIR" \
    "$RUNS_DIR" "$BUCKET_SNAPSHOT_DIR"
test -r "$BACKBONE_CHECKPOINT" || echo "Checkpoint missing or unreadable"
test -r "$TRAINING_CONFIG_PATH" || echo "Training YAML missing or unreadable"
df -h "$DATA_DIR"
```

Endoreg DB has additional runtime requirements such as the terminology directory and protected media storage. Provision those through the installed dependency's approved runtime configuration; an arbitrary empty database or terminology directory is not sufficient. In the archived tests, isolated temporary runtime directories are constructed explicitly for that purpose.

Optional helper: `python -m lx_ai.scripts.prepare_runtime_assets` provisions runtime assets/checkpoint in the source workflow. Inspect its configured download URL and verify trusted checkpoint provenance/checksum before using the artifact. Do not overwrite validated existing assets.

### 2.4 Expected filesystem *before* training

```text
data/
├── storage/
│   └── processed_videos_final/
│       └── <approved artifact resolved from VideoFile.processed_file>
├── frames/
│   └── generated/                 # may be empty; prior outputs may exist
└── model_training/
    ├── checkpoints/
    │   └── RN50_GastroNet-1M_DINOv1.pth
    ├── runs/
    ├── buckets/
    └── bucket_registry/           # may be absent on first run
        └── video_bucket_registry.json  # preserve existing assignments
```

Storage layout is illustrative for the recorded local setup. Actual protected paths come from Endoreg DB runtime/storage resolution. PostgreSQL database schema and video approval are separate prerequisites; creating directories will not create or populate the database. Existing frame images are not required when materialization is active and eligible video sources exist.

## 3. Development and production startup

### 3.1 Development — PostgreSQL (the workflow that completed)

The current archived `lx_ai/settings/settings_dev.py` explicitly configures PostgreSQL; setting DB_BACKEND=sqlite does not switch this settings module to SQLite. Direct DEV_DB_NAME, DEV_DB_USER and DEV_DB_PASSWORD variables are required by that file. This is the complete command pattern from the successful run, using placeholders and adding failure-aware logging.

```bash
# From the LX-AI repository root, in the compatible environment:
export DJANGO_ENV=development
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev
export DB_BACKEND=postgresql
export DJANGO_DB_ENGINE=django.db.backends.postgresql
export DEV_DB_ENGINE=django.db.backends.postgresql

export DEV_DB_NAME="<DATABASE_NAME>"
export DEV_DB_USER="<DATABASE_USER>"
export DEV_DB_HOST="<DATABASE_HOST>"   # e.g. localhost
export DEV_DB_PORT=5432
export DEV_DB_PASSWORD_FILE="<PATH_TO_AUTHORIZED_PASSWORD_FILE>"
export DJANGO_DB_PASSWORD_FILE="$DEV_DB_PASSWORD_FILE"
# Do not echo this value or enable shell xtrace.
export DEV_DB_PASSWORD="$(cat "$DEV_DB_PASSWORD_FILE")"

# Stop and investigate if any command fails.
pg_isready -h "$DEV_DB_HOST" -p "$DEV_DB_PORT"
python manage.py check
python manage.py shell -c 'from django.db import connection; connection.ensure_connection(); print("Connected:", connection.vendor)'
python manage.py migrate --check

set -o pipefail
python -u lx_ai/run_training.py 2>&1 | tee training_postgres.log
```

The DEV_DB_ENGINE variable is retained from the established command pattern; current dev settings hard-code the PostgreSQL engine. The file variable alone does not satisfy the direct DEV_DB_PASSWORD lookup. `pg_isready` proves that a server accepts connections, not that the chosen role can authenticate or query the training tables. The Django connection and data preflight below are necessary. Run each step in order and do not launch training after a failed check.

Alternative entry point: `python -u -m lx_ai.run_training`. In an installed wheel without `manage.py` or the repository-relative config, provide the full YAML path and a compatible configured Django environment explicitly. The source checkout is the documented full development workflow.

### 3.2 Production/service execution

Use the approved deployment environment (for example its managed systemd environment file), the service account, protected storage and master key configuration. Production differs from development in more than the database password.

```bash
export DJANGO_ENV=production
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_prod
export DB_BACKEND=postgresql
export DJANGO_DB_ENGINE=django.db.backends.postgresql
export DJANGO_DB_HOST="<DATABASE_HOST>"
export DJANGO_DB_PORT=5432
export DJANGO_DB_NAME="<DATABASE_NAME>"
export DJANGO_DB_USER="<DATABASE_USER>"
export DJANGO_DB_PASSWORD_FILE="<AUTHORIZED_PASSWORD_FILE>"
export DJANGO_DB_SSLMODE="<APPROVED_SSL_MODE>"
# Set the real managed secret only when required; do not expose its contents:
export LX_ANNOTATE_MASTER_KEY_FILE="<AUTHORIZED_MASTER_KEY_FILE>"
# Runtime roots, protected media and training paths come from the deployment configuration.
```

The production AppConfig resolves DJANGO_DB_PASSWORD or DJANGO_DB_PASSWORD_FILE. Ensure stale direct password values are not overriding the intended file. Configure TLS/SSL according to the actual database security policy. The production settings have DEBUG=False and LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA=False; the deployment role, approved paths and keys must be correct.

Preflight commands (run under the authorized service account):

```bash
pg_isready -h "$DJANGO_DB_HOST" -p "$DJANGO_DB_PORT"
python manage.py check
python manage.py migrate --check
python manage.py makemigrations --check --dry-run
python manage.py shell -c 'from django.db import connection; connection.ensure_connection(); print(connection.vendor)'
python -m lx_ai.utils.production_verification --env-file "<PRODUCTION_ENV_FILE>" --video-limit 5
```

The verification utility performs runtime, dependency, DB, storage, media and artifact checks, including controlled write probes. It checks a bounded selection of videos, not necessarily the exact YAML dataset; run the dataset-specific preflight in section 4 too. Its simple environment-file reader is not a full shell evaluator: supply expanded values. Optional `--extract --extract-limit 2` performs actual sample extraction and may write/reuse generated outputs; run only when authorized. See `python -m lx_ai.utils.production_verification --help` for the installed implementation.

After all gates pass, use the same synchronous launch command as development, but with prod settings and service-defined paths. No encrypted clinical media should be copied to an unprotected development directory. Migration changes, database imports and approval changes are separate, authorized operations; training is not a database migration mechanism.

### 3.3 Modes — what the current source actually supports

| Mode | Current behavior |
| --- | --- |
| PostgreSQL / production | ORM repository, prod settings, protected storage. Requires compatible dependency versions and validated media. |
| PostgreSQL / development | ORM repository with explicit dev settings; narrowly scoped local plaintext support. |
| SQLite | Repository factory accepts SQLite when actual Django backend is SQLite. The named dev settings currently use PostgreSQL. Tests explicitly use isolated SQLite. Do not assume production schema/media compatibility in arbitrary SQLite. |
| JSONL | Configuration accepts jsonl and a jsonl_path; legacy input path exists. Review findings: current downstream video grouping and metadata requirements are not fully satisfied by this path. Not verified as an equivalent end-to-end production pipeline. |
| CSV import | Separate legacy script, not a direct data_source selection. Inspect the schema before using it. |

## 4. Database tables, relations and preflight

### 4.1 Which database and which tables?

Endoreg DB owns the schema, not LX-AI. The active PostgreSQL connection is the one Django uses when it loads the Endoreg DB models. There is no independent training SQL connection in the current repository factory. Historical/default table names below use the `endoreg_db_` prefix; confirm against the installed Endoreg DB revision and actual database. Do not run ad hoc INSERT/UPDATE scripts to repair a schema or manufacture training data.

| Model / default table suffix | Main data and relationship |
| --- | --- |
| AIDataSet / aidataset | id, name, dataset_type (image), ai_model_type (image_multilabel_classification), is_active and import identity where supported. YAML dataset_ids select its PKs. |
| aidataset_image_annotations | Explicit M2M membership: aidataset_id → AIDataSet.id, imageclassificationannotation_id → ImageClassificationAnnotation.id. Essential input. |
| ImageClassificationAnnotation / imageclassificationannotation | id, frame_id, label_id, value, annotator, information_source_id, model_meta_id where supported. Multiple rows can refer to one frame. |
| Frame / frame | id (PK), video_id, frame_number (zero-based decode ordinal), relative_path, timestamp (seconds), presentation_timestamp (integer native ticks), is_extracted where supported. |
| VideoFile / videofile | id, UUID, center, joined_dataset, state_id, processed_file, processed_video_hash, raw_video_hash, storage mode, streamable paths, fps, frame_count, frame_dir, meta. |
| VideoState / videostate | Genuine anonymization validation, processing error state, approved hash, role-specific outside-segment/export readiness indicators where supported. |
| LabelSet / labelset | id, version and M2M to labels; both id and version must match YAML. |
| labelset_labels | labelset_id → LabelSet; label_id → Label. |
| Label / label | id, name; effective model class order comes from ascending label ID. |
| Center, InformationSource, LabelType | Supporting provenance, annotation origin and vocabulary. |
| aidataset_videos | Dataset-to-video membership where present. Not a substitute for image-annotation membership. |
| aidataset_video_annotations / LabelVideoSegment | Segment membership, video_file_id, label_id, source_id and half-open start/end frame ranges. Supporting upstream data, not directly the training image rows. |

```text
AIDataSet (selected by dataset_ids)
  └── image_annotations (M2M)
       └── ImageClassificationAnnotation (annotation PK, value)
            ├── Frame (frame PK, zero-based frame_number, native PTS)
            │    └── VideoFile (video PK)
            │         ├── VideoState (approved media state)
            │         └── processed_file + hash + canonical timeline
            └── Label (label PK)
                 └── LabelSet.labels (selected by exact id + version)
```

Important: a video attached to a dataset is not automatically a dataset's image annotation. Training retrieves explicit image annotations through `AIDataSet.get_image_annotations_queryset()`, so an empty membership can yield zero training examples even if the video and its frames exist.

### 4.2 Discover actual tables and fields (read-only)

After successful Django setup, run the following. This uses Django metadata rather than guessing names from an old schema.

```bash
python manage.py shell <<'PY'
from django.apps import apps
from django.db import connection
connection.ensure_connection()
print("Active database vendor:", connection.vendor)
for name in ("AIDataSet", "ImageClassificationAnnotation", "Frame",
             "VideoFile", "VideoState", "LabelSet", "Label"):
    model = apps.get_model("endoreg_db", name)
    print("\n", name, "→", model._meta.db_table)
    for field in model._meta.concrete_fields:
        print(" ", field.name, "column:", field.column)
    for field in model._meta.many_to_many:
        print(" M2M:", field.name, "through:", field.remote_field.through._meta.db_table)
print("\nExisting Endoreg DB tables:")
for table in sorted(connection.introspection.table_names()):
    if table.startswith("endoreg_db_"):
        print(table)
PY
```

For PostgreSQL interactive inspection, use the authorized read-only role where available, with password supplied by an approved mechanism (not in command history):

```bash
psql -h "$DEV_DB_HOST" -p "$DEV_DB_PORT" -U "$DEV_DB_USER" -d "$DEV_DB_NAME"
```

```sql
\conninfo
\dt endoreg_db_*
\d endoreg_db_aidataset
\d endoreg_db_aidataset_image_annotations
\d endoreg_db_imageclassificationannotation
\d endoreg_db_frame
\d endoreg_db_videofile
\d endoreg_db_videostate
\d endoreg_db_labelset
\d endoreg_db_labelset_labels
\d endoreg_db_label
```

Use actual discovered table/column names if they differ. Exit with `\q`. Do not dump patient/clinical records, secret columns or complete timeline JSON into shared logs.

### 4.3 Dataset and labelset checks for the exact YAML

Replace the three example selection values to match your YAML. This script checks the explicit annotation membership and labelset support. It is an inspection, not a media export or database update.

```bash
python manage.py shell <<'PY'
from django.db.models import Count, Q
from endoreg_db.models import AIDataSet, LabelSet, VideoFile

DATASET_IDS = [2]
LABELSET_ID = 2
LABELSET_VERSION = 2

labelset = LabelSet.objects.get(pk=LABELSET_ID, version=LABELSET_VERSION)
labels = list(labelset.labels.order_by("pk").values_list("pk", "name"))
if not labels:
    raise RuntimeError("Empty labelset")
label_ids = [pk for pk, _ in labels]
print("Labelset classes:", labels)
all_videos = set()
all_frames = set()
for dataset_id in DATASET_IDS:
    dataset = AIDataSet.objects.get(pk=dataset_id)
    print("\nDataset", dataset.pk,
          "type:", getattr(dataset, "dataset_type", None),
          "model type:", getattr(dataset, "ai_model_type", None),
          "active:", getattr(dataset, "is_active", None))
    a = dataset.get_image_annotations_queryset()
    valid = a.filter(frame__isnull=False, frame__video__isnull=False,
                     label__isnull=False)
    selected = valid.filter(label_id__in=label_ids)
    print("Membership rows:", a.count(), "valid rows:", valid.count(),
          "labelset rows:", selected.count())
    if not selected.filter(value=True).exists():
        raise RuntimeError(f"No positive labelset rows in dataset {dataset_id}")
    print("Known-positive rows:", selected.filter(value=True).count())
    print("Known-negative rows:", selected.filter(value=False).count())
    print("Label support, distinct frames, before sampling:")
    for row in selected.order_by().values("label_id").annotate(
        positives=Count("frame_id", distinct=True, filter=Q(value=True)),
        negatives=Count("frame_id", distinct=True, filter=Q(value=False)),
    ).order_by("label_id"):
        print(row)
    videos = set(selected.order_by().values_list("frame__video_id", flat=True).distinct())
    frames = set(selected.order_by().values_list("frame_id", flat=True).distinct())
    all_videos.update(videos)
    all_frames.update(frames)
    conflicts = selected.order_by().values("frame_id", "label_id").annotate(
        values=Count("value", distinct=True)
    ).filter(values__gt=1)
    print("Conflicting frame/label pairs:", conflicts.count())
    print("Videos:", len(videos), "frames:", len(frames))
print("\nDistinct videos across selected datasets:", len(all_videos),
      "distinct frames:", len(all_frames))
for v in VideoFile.objects.filter(pk__in=all_videos).defer("meta").order_by("pk"):
    state = getattr(v, "state", None)
    print("Video", v.pk, "logical frames", v.frames.count(),
          "processed file set", bool(v.processed_file),
          "processed hash set", bool(v.processed_video_hash),
          "approved", getattr(state, "anonymization_validated", None),
          "processing_error", getattr(state, "processing_error", None))
PY
```

For very large datasets, replace the in-memory set accumulation with database-backed distinct counts/unions. Confirm actual schema/API fields in the installed Endoreg DB version. The script prints counts prior to temporal sampling and final label filtering, so the final report can legitimately differ. A video state summary is not a substitute for genuine approval or content verification.

### 4.4 Equivalent PostgreSQL joins (for diagnosis)

These statements use historical/default table and column names; first inspect schema as above. The examples select IDs 2/2/version 2, not production-specific values.

```sql
BEGIN READ ONLY;
SELECT id, name FROM endoreg_db_aidataset ORDER BY id;
SELECT id, version FROM endoreg_db_labelset ORDER BY id, version;
SELECT l.id, l.name
FROM endoreg_db_labelset AS ls
JOIN endoreg_db_labelset_labels AS lsl ON lsl.labelset_id = ls.id
JOIN endoreg_db_label AS l ON l.id = lsl.label_id
WHERE ls.id = 2 AND ls.version = 2
ORDER BY l.id;

-- Explicit membership and logical frame counts by video.
SELECT m.aidataset_id, f.video_id,
       COUNT(*) AS annotation_rows,
       COUNT(DISTINCT a.frame_id) AS unique_frames
FROM endoreg_db_aidataset_image_annotations AS m
JOIN endoreg_db_imageclassificationannotation AS a
  ON a.id = m.imageclassificationannotation_id
JOIN endoreg_db_frame AS f ON f.id = a.frame_id
WHERE m.aidataset_id IN (2)
GROUP BY m.aidataset_id, f.video_id
ORDER BY m.aidataset_id, f.video_id;

-- Positive/negative support restricted to the selected labelset.
SELECT a.label_id, l.name,
       COUNT(DISTINCT a.frame_id) FILTER (WHERE a.value IS TRUE) AS positive_frames,
       COUNT(DISTINCT a.frame_id) FILTER (WHERE a.value IS FALSE) AS negative_frames
FROM endoreg_db_aidataset_image_annotations AS m
JOIN endoreg_db_imageclassificationannotation AS a
  ON a.id = m.imageclassificationannotation_id
JOIN endoreg_db_frame AS f ON f.id = a.frame_id
JOIN endoreg_db_label AS l ON l.id = a.label_id
JOIN endoreg_db_labelset_labels AS lsl ON lsl.label_id = a.label_id
JOIN endoreg_db_labelset AS ls ON ls.id = lsl.labelset_id
WHERE m.aidataset_id IN (2) AND ls.id = 2 AND ls.version = 2
  AND f.video_id IS NOT NULL
GROUP BY a.label_id, l.name
ORDER BY a.label_id;
ROLLBACK;
```

Useful follow-up checks: duplicate or conflicting annotations on the same frame/label; frames without videos; exact labelset version; dataset active/type; approved media source; usable frame count and PTS. Use the supported ingestion/curation workflow for data correction. Do not insert fake negatives or change approval flags merely to make preflight pass.

## 5. Media, encryption, timestamps and frame extraction

### 5.1 Processed file, canonical timeline and approval

The training source is `VideoFile.processed_file` — the processed, approved generation. Endoreg DB owns resolution of its storage reference to a file or protected stream. The database `processed_video_hash` must match the verified actual content. Verify media readiness, approved anonymization, absence of processing errors, and role-specific requirements (e.g. outside segments removed and readiness hash in the applicable deployment). Production approval must be genuine, not set to bypass checks.

| Contract or field | Meaning |
| --- | --- |
| Frame.id | Database primary key; used in generated filenames. |
| Frame.frame_number | Zero-based decode ordinal; frame 0 is valid. Not the ID. |
| Frame.presentation_timestamp | Integer PTS in the source stream's rational time base. |
| Frame.timestamp | Time in seconds consistent with verified canonical mapping. |
| VideoFile.fps | Frame rate descriptor; cannot reconstruct arbitrary variable-rate native PTS. |
| VideoFile.meta | Persisted timeline/provenance information. |
| VideoSourceTimelineEvidence | pts_v1 evidence, source probe, artifact identity/content digest, time base, native mapping and bounds. |
| CanonicalFrameTimeline | Authoritative exact native presentation timestamp sequence for the verified artifact. |
| CanonicalTimelineHistoryEntry | Provenance of before/after timeline generation where defined; must not invent transformation ancestry. |

Exact fields and APIs are version-dependent. Historical Endoreg DB functions used or discussed: `assert_video_media_export_ready`, `verified_video_source_hash`, `artifact_frame_timeline`, `validate_frame_timeline_coordinate`, `has_reconciled_video_timeline`, `backfill_missing_video_timestamps`. The current training bridge imports the public readiness function. The dependency source is excluded from this LX-AI archive; confirm these imports/behavior in the active checkout.

### 5.2 How to inspect a local approved video

Only for an authorized local plaintext processed artifact; do not pass an encrypted file directly to FFmpeg.

```bash
VIDEO="<PATH_TO_AUTHORIZED_PROCESSED_MP4>"
ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,avg_frame_rate,r_frame_rate,time_base,start_time,duration,nb_frames \
    -of json "$VIDEO"
ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=nb_read_frames,time_base -of json "$VIDEO"
ffprobe -v error -select_streams v:0 -read_intervals '%+#20' -show_frames \
    -show_entries frame=pts,pts_time,best_effort_timestamp,best_effort_timestamp_time \
    -of csv=p=1 "$VIDEO"
sha256sum "$VIDEO"
```

The packet-limited preview is not a complete canonical sequence; counting reads the video and may take time. For encrypted production storage use the authorized Endoreg DB verification/extraction helpers instead.


### 5.3 Development-only plaintext vs encrypted production

The current LX-AI integration bridge is `lx_ai/integrations/endoreg_db/media/legacy_bridge.py`.

**Permitted dev plaintext branch (all conditions required):**

1. LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA is true, Django DEBUG is true, settings module is exactly lx_ai.settings.settings_dev, and deployment role is standalone.
2. Processed file exists and resolves inside the allowed canonical anonymized-video root. Reject traversal or out-of-root paths.
3. The file is a regular MP4 with expected ftyp signature and does not have the encrypted storage MAGIC header.
4. Existing media export readiness checks still run with verify_content=False only for this branch. An independent SHA-256 of the actual plaintext artifact must equal the approved canonical hash.
5. The bridge temporarily attaches a FileSystemStorage instance on that processed FieldFile, scoped to the verified local path. This prevents a later canonical timeline/source-hash lookup from initializing LazyEncryptedStorage just to read an explicitly permitted plaintext file.
6. Restore original storage in a finally block after extraction.

This is why the earlier master-key error was solved without providing a key for a genuine local plaintext development video. It is not a decryption bypass. If an encryption key happens to be configured, a qualifying plaintext artifact still uses the scoped plaintext path. If the artifact is encrypted, it must use the authorized encrypted workflow even in development.

**Encrypted / production branch:** use the unchanged Endoreg DB export policy and storage streaming/decryption workflow. Use LX_ANNOTATE_MASTER_KEY or LX_ANNOTATE_MASTER_KEY_FILE with the correct authorized real key (and any other installed storage requirements). A key for a different encryption generation cannot unlock the artifact. Never set DEBUG or the development flag to true in production to bypass a key error.

The context manager normally cleans up temporary decrypted materialized files; the source has a potential cleanup gap if an exception occurs while writing the temporary file before entering its cleanup-protected block. Test that failure path and restrict the temporary directory and file permissions. Generated JPEGs and logs also require protected storage/access controls and retention rules; encryption of input video does not automatically encrypt training output.

### 5.4 Extraction routing and mapping

```text
ensure_training_frames_available
  → EndoRegDBMediaAdapter.materialize_frames
  → materialize_frames_for_lxai_annotations
  → group requested annotation IDs into unique frame PKs by video
  → validated processed-video context
  → Endoreg DB _extract_and_move_transcoded_frames
  → exact PTS route when available (canonical timeline verification)
  → otherwise supported local frame-number / legacy FPS fallback
  → selected FFmpeg output mapped to frame_<database PK>.jpg
  → annotation_id → generated image path
```

**PTS-first extraction with a compatible fallback:** LX-AI delegates frame extraction to Endoreg DB and forwards the configured FPS as part of the materialization request. The preferred route uses persisted exact presentation timestamps (PTS) and verifies them against the canonical timeline of the processed artifact.

| Source condition | Extraction behavior |
| --- | --- |
| Canonical PTS coordinates available | Extract the requested frames by exact native PTS. Preserve the original frame identity and time base. |
| Eligible local source without complete PTS coordinates | Use the supported local frame-number extraction route, including the streamed selected-frame implementation and selected decode-index fallback. FPS remains available as a legacy extraction parameter where supported by Endoreg DB. |
| Streamed local extraction fails | The integration retains the prototype's local selected-frame extraction fallback for supported inputs. |
| Encrypted/non-local source requiring exact PTS | Retain the protected storage and exact-coordinate requirements. |
| Existing valid generated image with overwrite=false | Reuse the image and preserve its frame-PK mapping. |

The merged Endoreg DB implementations preserve both the prototype exact-PTS/selected-frame extraction and the LX-AI streamed optimization. The `frame_materialization.fps` setting supplies the configured FPS to the dependency's compatible extraction interfaces; this is not a request to resample an exact-PTS video. An invalid or conflicting canonical PTS must not be bypassed using FPS. Frame identity is preserved through the frame database primary key in all supported extraction routes.

One frame can have several annotation IDs. Extraction must produce a single image path for that frame PK, and all its annotation IDs map to that same path. `overwrite: false` reuses existing outputs; review cache provenance before reusing them after a video generation changes. The current bridge verifies expected paths exist but does not establish a generation-specific output hash or guarantee image decode/nonzero size in every pathway. Validate generated files and use a deliberately fresh, approved output location when generations change.

### 5.5 Timeline/media preflight (version dependent)

Historical structural check from the original guide, using the corresponding Endoreg DB APIs if present:

```bash
python manage.py shell <<'PY'
from endoreg_db.models import AIDataSet, LabelSet, VideoFile
from endoreg_db.schemas.persisted_json import VideoFileMetaPayload
from endoreg_db.services.video_files.timestamp_backfill import has_reconciled_video_timeline
d = AIDataSet.objects.get(pk=2)
ls = LabelSet.objects.get(pk=2, version=2)
a = d.get_image_annotations_queryset()
assert a.filter(label_id__in=ls.labels.values("pk"), value=True).exists()
for v in VideoFile.objects.filter(pk__in=a.values("frame__video_id")):
    assert v.processed_file and v.processed_video_hash
    assert v.state and v.state.anonymization_validated
    assert not v.state.processing_error
    payload = VideoFileMetaPayload.model_validate(v.meta or {})
    assert has_reconciled_video_timeline(v, payload)
    print("Timeline structural check:", v.pk, v.frames.count())
PY
```

Use matching installed APIs or fail the check; do not weaken readiness because a function moved. This does not read or authenticate all artifact bytes. The runtime bridge and production verifier perform the appropriate media path and hash checks; full requested-coordinate verification must succeed. Backfill/reconciliation is an authorized data repair process, not a routine training step. The developer-only prepare_dev_video_timeline.py script, when present, is for controlled test fixtures; never use it to create false production provenance.

## 6. Complete YAML configuration

File: `lx_ai/ai_model_config/train_sandbox_postgres.yaml`. The following is the effective configuration in the reviewed archive and matches the reported successful development run. IDs and paths are examples for that sandbox; replace them using the database preflight. Use a distinct YAML for a production experiment.

```yaml
dataset_uuid: sandbox_ds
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

num_epochs: 2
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

### 6.1 Field-by-field reference

| YAML key | Required choice / behavior |
| --- | --- |
| dataset_uuid | Run/dataset identifier used in filenames. Not a database UUID lookup in this workflow. Use descriptive unique value for new experiments; safe path-friendly names. |
| data_source | postgres or jsonl; postgres invokes the repository factory using the configured Django vendor. |
| dataset_ids | Actual integer AIDataSet PK list. Use e.g. [2, 3] only after verifying both datasets' explicit image annotation membership. |
| labelset_id | Actual LabelSet PK. |
| labelset_version_to_train | Exact version associated with that PK, not necessarily ID. |
| treat_unlabeled_as_negative | false masks absent labels; true applies closed-world assumptions and marks missing labels known negative. |
| base_dir | Training data root; typically DATA_DIR. |
| training_root | Artifact root; also determines persistent registry location. |
| checkpoints_dir | Checkpoint directory. |
| runs_dir | Model weights, metadata and data validation reports. |
| backbone_name | gastro_rn50, resnet50_imagenet, resnet50_random, efficientnet_b0_imagenet. |
| backbone_checkpoint | Trusted pretrained checkpoint path for GastroNet. Other architectures have their own initialization logic. |
| freeze_backbone | Disables backbone parameter gradients; does not by itself guarantee frozen BatchNorm statistics. |
| num_epochs | Positive epoch count; 2 is the illustrative development configuration. Set the intended duration for each production experiment. |
| batch_size | Positive batch size based on hardware and memory. |
| lr_head / lr_backbone | Separate AdamW parameter-group learning rates. |
| gamma_focal / alpha_focal | Focal modulation and positive/negative balance hyperparameters. |
| use_scheduler | Enable warmup/cosine scheduling when supported. |
| warmup_epochs | Number of warmup epochs. Prefer compatible value below num_epochs for a meaningful cosine phase. |
| min_lr | Scheduler lower learning-rate setting. |
| device | auto selects CUDA if available, otherwise CPU; choose cpu or cuda intentionally as supported by hardware. |
| random_seed | Configured seed value; does not guarantee reproducibility unless actually applied to all relevant random generators. |
| bucket_policy.num_buckets | Total stable buckets, minimum 3 in current configuration. Do not change for an existing registry without a split migration. |
| bucket_policy.validation_buckets | Current validator requires one valid validation-bucket ID. |
| bucket_policy.test_buckets | Current validator requires one valid test-bucket ID, distinct from validation. Remaining IDs are training buckets. |
| save_bucket_snapshot | Write current assignment/role metadata under BUCKET_SNAPSHOT_DIR. Registry is persistent independently of this flag. |
| temporal_sampling.enabled | Reduce redundant temporal frames before materialization. |
| max_frames_per_sequence | Maximum selected frames from one sequence. |
| min_distance_frames | Desired minimum ordinal distance in long-sequence selection, not a promise for every selected pair. |
| sequence_gap_frames | Separate sequences when the annotated-frame gap exceeds configured threshold. |
| split_on_label_change | Start new sequence if the positive-label set changes. |
| rare_label_aware | Prefer rare positive labels and multilabel frames. |
| frame_materialization.enabled | Request missing/selected frame images through the Endoreg DB integration. When disabled, existing resolved frame paths must be readable. |
| output_root | Generated image base. |
| fps | FPS forwarded to Endoreg DB for compatible legacy/fallback extraction; canonical native PTS remains the preferred route and is not resampled. |
| ext | Desired generated image extension, e.g. jpg. |
| overwrite | Replace existing frame outputs only if deliberately true. |
| create_dirs (optional) | Configuration creates selected directories by default. Not all Endoreg DB storage roots are provisioned by this option. |
| jsonl_path (optional) | Legacy JSONL input path for jsonl data_source; not needed by PostgreSQL workflow. Verify downstream limitations. |
| updated_at (metadata/default) | Configuration timestamp; preserve managed metadata rather than invent values. |

The source validates configuration via TrainingConfig. Environment variables in path fields must be expanded to usable paths. No percentage-based val_split/test_split from old examples is needed in this bucket-based workflow.

### 6.2 Select the model architecture in YAML

The framework supports multiple interchangeable backbones through the same multi-label training pipeline. The selected model, initialization, freeze mode and effective number of labels are handled by `lx_ai/ai_model/model_backbones.py` via `create_multilabel_model()`. No source-code change is needed to choose any of the four supported backbones.

| YAML backbone_name | Initialization | Typical configuration |
| --- | --- | --- |
| gastro_rn50 | ResNet50 loaded from a trusted GastroNet pretrained checkpoint | Transfer learning from gastrointestinal endoscopy images. Provide backbone_checkpoint; optionally freeze. |
| resnet50_imagenet | ResNet50 initialized with torchvision ImageNet pretrained weights | General-purpose pretrained transfer learning; no GastroNet checkpoint required. |
| resnet50_random | ResNet50 initialized without pretrained weights | Train from scratch; freeze_backbone=false is appropriate to learn the feature extractor. |
| efficientnet_b0_imagenet | EfficientNet-B0 initialized with torchvision ImageNet pretrained weights | Alternative pretrained, compact CNN backbone. |

Use **one** of these alternative YAML fragments in each training configuration:

```yaml
backbone_name: gastro_rn50
backbone_checkpoint: $BACKBONE_CHECKPOINT
freeze_backbone: true
```

```yaml
backbone_name: resnet50_imagenet
backbone_checkpoint: null
freeze_backbone: true
```

```yaml
backbone_name: resnet50_random
backbone_checkpoint: null
freeze_backbone: false
```

```yaml
backbone_name: efficientnet_b0_imagenet
backbone_checkpoint: null
freeze_backbone: true
```

Select `freeze_backbone: false` for full fine-tuning, or true for head-focused training with pretrained feature parameters frozen. The pretrained torchvision alternatives need their trusted weights available in the approved cache/environment. The classification head is sized from the effective labelset, not from ImageNet's original class count. For non-GastroNet models remove the unused GastroNet checkpoint setting or set it to null; check runtime checkpoint diagnostics for the chosen configuration. Compare experiments using independent evaluation data and preserve the model-specific metadata and label order for inference.

### 6.3 Select the label semantics in YAML

The same training architecture supports different annotation styles without changes to the loss function, data loader or model implementation.

```yaml
treat_unlabeled_as_negative: false
```

Open-world mode: explicit positive labels are known positives, explicit negative labels are known negatives, and absent labels are ignored using a mask. With explicit known negatives, calculate standard metrics on known positions; when annotations have positives only, use the positives-only evaluation mode.

```yaml
treat_unlabeled_as_negative: true
```

Closed-world mode: absent labels are interpreted as negative and included in training/evaluation. Use this only for datasets where an absent annotation genuinely means negative. Explicit positives and explicit negatives retain their values.

| Annotation available | false: target / mask | true: target / mask |
| --- | --- | --- |
| value=true | 1 / 1 | 1 / 1 |
| value=false | 0 / 1 | 0 / 1 |
| No row for this label | 0 / 0 (ignored) | 0 / 1 (negative) |

A dataset can contain simultaneous positive labels for one image; sigmoid outputs and masked multi-label focal loss handle each class independently.

### 6.4 Training with multiple datasets and videos

The production workflow supports any number of selected eligible datasets and their associated videos within the available resources. For example, after checking the actual database IDs:

```yaml
dataset_uuid: multi_dataset_experiment
data_source: postgres
dataset_ids: [2, 3, 4]    # illustrative IDs; use actual database values
labelset_id: 2           # illustrative
labelset_version_to_train: 2
treat_unlabeled_as_negative: false
```

Each dataset contributes its explicit image annotations. Sampling groups frames by video within each dataset. The materialization bridge deduplicates selected frame requests within each video and maps each annotation to its correct image. The combined dataset uses a common effective label space, and the persistent registry keeps the same video in the same bucket even if it appears in more than one selected dataset. Validation and test roles are determined by the actual video assignments rather than a random per-frame split. Adding datasets does not require changing the model code. The maintainer confirms this multi-dataset, multi-video workflow has run successfully in production.

### 6.5 What to change for a different dataset or production run

1. Query the actual dataset IDs and labelset version using section 4. Include datasets only with explicit membership and appropriate label semantics.
2. Choose a unique dataset_uuid and approved run/output roots. Preserve the registry for the same database/video identity namespace.
3. Confirm sufficient independent videos, known positives and known negatives across intended roles. If only one video exists, do not claim independent validation/test results.
4. Choose sampling policy according to the real task and frame timing, not solely reduction percentage. Review rare-label retention.
5. Choose the supported backbone and verified checkpoint, epochs, batch size, warmup and learning rates. A production run may use more epochs (e.g. 30 as an experiment setting), but the appropriate number must be justified by validation.
6. Confirm materialization paths and protection, and decide whether cached output is valid. Run preflight before training.

## 7. End-to-end execution and integration contracts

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

### 7.1 Startup, data acquisition and media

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

Sampling and materialization happen **per dataset, before labelset filtering**. Short sequences at or below the maximum size are returned intact. Native PTS is preferred; compatible local frame-number extraction and the legacy FPS argument support fallback paths as described in section 5.4. With `overwrite: false`, existing outputs may be reused; verify their provenance when reusing an output directory.

### 7.2 Dataset construction and leakage control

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

### 7.3 Training, evaluation and persistence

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
| 25. Save | Write model `state_dict` and metadata JSON; return model path, metadata path and history. Entry point reports completion if it returns normally. | Model artifacts on disk | Trainer, `run_training.py` |

### 7.4 Output contract

| Artifact | Location / meaning |
| --- | --- |
| Generated images | `FRAME_MATERIALIZATION_OUTPUT_ROOT/video_<video_id>/frame_<frame_id>.<ext>` |
| Persistent assignments | `TRAINING_ROOT/bucket_registry/video_bucket_registry.json` |
| Optional split snapshot | Timestamped directory under `BUCKET_SNAPSHOT_DIR`: all assignments, train/validation/test bucket lists and run metadata JSON |
| Dataset validation reports | `RUNS_DIR/dataset_<dataset_uuid>_reports/`: JSON and label/examination CSV reports |
| Model weights | `RUNS_DIR/dataset_<dataset_uuid>_<backbone_name>_v<labelset_version>_multilabel.pth` |
| Model metadata | Same basename with `_meta.json`: config, labelset, effective label names and original indices, history, final standard test metrics, bucket policy and sizes |

Use a unique run identifier to avoid overwriting model/report files. The entry point does not automatically publish a model to a production model registry or deploy inference. Those are separate workflows.

### 7.5 Integration contracts

The refactor separates LX-AI training logic from Endoreg DB access. The following interfaces are defined in `lx_ai/integrations/endoreg_db/contracts.py`.

| Contract | Signature / result | Responsibility |
| --- | --- | --- |
| `DatasetRepository` | `get_annotations(dataset_id: int) -> list[AnnotationDTO]` | Explicit dataset membership retrieval |
| `LabelSetRepository` | `get_labelset(labelset_id: int, labelset_version: int) -> LabelSetDTO` | Exact version and stable label ordering |
| `DatabaseRepository` | Combines both repository protocols | Common training-facing database boundary |
| `FrameMaterializer` | `materialize_frames(*, annotation_ids, output_root, fps, ext='jpg', quality=2, overwrite=False) -> dict[int, str]` | Annotation identity to materialized image path |
| `ProcessedVideoProvider` | `plaintext_processed_video_path(video) -> AbstractContextManager[Path]` | Scoped access to readable video, including expected cleanup of temporary plaintext |

Concrete implementations: `DjangoORMRepository` and `EndoRegDBMediaAdapter`. The protocols are structural interfaces, not runtime schema validation by themselves. Endoreg DB remains responsible for ORM schema, protected storage and media policy.

### 7.6 DTO boundary

Defined in `lx_ai/integrations/endoreg_db/dto.py` and normalized by `database/mappers.py`.

| DTO | Fields |
| --- | --- |
| `AnnotationDTO` | `dataset_id`, `annotation_id`, `frame`, `label`, `value`, `annotator`; optional legacy `annotation` dictionary |
| `FrameDTO` | `id`, `relative_path`, `frame_number`, `timestamp`, `file_path`, `frame_dir`, `old_examination_id`, `video_id`, `video_uuid`, `processed_file`, `video_fps`; optional `resolved_frame_path` |
| `LabelDTO` | `id`, `name` |
| `LabelSetDTO` | `id`, `version`, `labels` |

`FrameDTO` does not expose native `presentation_timestamp` in the reviewed snapshot. Exact PTS validation happens in Endoreg DB using the annotation/frame database identity, not by reconstructing ticks from DTO seconds or FPS. Frame PK and frame ordinal are different identities and must never be interchanged.

### 7.7 Canonical media and timeline contract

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

### 7.8 Dataset and split contracts

- All per-sample arrays (paths, frame IDs, video IDs, dataset IDs, vectors and masks) must align.
- Label order and output dimension must remain consistent through training and inference.
- Unknown target and mask semantics must be preserved through preprocessing and loss.
- Every video belongs to one bucket; frame and examination integrity checks must also pass.
- Split indices must be disjoint; nonempty evaluation splits and class support are additional production acceptance gates.
- Model output is a state dictionary plus metadata, not a self-contained deployed service.

## 8. Label semantics, sampling and model training

### 8.1 How annotations become targets

The repository retrieves annotation rows for each selected dataset, joins to frame/video/label, defers large video.meta payload, iterates in chunks of 2000, and maps each row to AnnotationDTO. Repository selection normalizes PostgreSQL/SQLite aliases and checks the actual Django vendor. The stable DTO and protocol boundary allows unit tests to inject repositories and adapters rather than needing service data.

Temporal sampling acts before the final labelset filtering. It preserves all annotations attached to a chosen frame. A selected frame can therefore contain no label relevant to the effective labelset. Current code groups frames by identity, maps each surviving label position, and retains classes with positive support. Multiple rows for the same frame and label write into the same vector; this is not a consensus or voting method. Check duplicates and conflicting values and define the authoritative annotation policy.

Example with ordered classes water_jet, instrument, outside:

| Available label information | Targets (open-world) | Mask |
| --- | --- | --- |
| instrument true, outside false, no water_jet annotation | [unknown, 1, 0] | [0, 1, 1] |
| water_jet true and instrument true, no outside annotation | [1, 1, unknown] | [1, 1, 0] |
| none of the effective classes annotated | [unknown, unknown, unknown] | [0, 0, 0] |

In Torch targets unknowns become numerical zeros, but mask prevents contributing to the loss and metrics. In closed-world mode all missing labels become known zeros; only enable when annotations are exhaustive. Explicit true/false must be genuine boolean values. Audit nullable or string legacy values, because naive bool conversion can misrepresent unknowns or strings. Evaluate duplicate membership across datasets; current per-frame metadata can keep the first dataset identity rather than every membership.

### 8.2 Temporal sampling semantics

For each dataset, combine annotations per frame and group frames by video and ascending zero-based ordinal. Split sequences when gaps exceed sequence_gap_frames and optionally whenever the set of positive labels changes. Long sequences use configured spacing, frame cap and rare-label/multilabel priority. Short sequences at or below max_frames_per_sequence are kept intact; minimum distance is not enforced universally. The settings 50 and 250 correspond approximately to 1 s and 5 s only at constant 50 FPS. Distances are not a native PTS time filter.

Sampling changes the observed class distribution (it is not a uniform sample of all frames). In the current pipeline it reduces both data duplication and expensive media extraction, and leaves selected annotation relationships intact. Check rare-label coverage against the unsampled dataset and use a representative evaluation strategy. Do not equate annotation reduction with model quality.

### 8.3 Model and optimization

- Each frame is loaded as RGB, resized to 224 × 224, converted to floating-point CHW tensor and normalized with ImageNet channel statistics.
- MultiLabelDatasetSpec validates aligned sample arrays and target/mask dimensions; EndoMultiLabelDataset yields image, labels and mask. Trainer uses fixed split indices, training shuffling, four workers and pinned memory in the archived implementation.
- GastroNet ResNet50 checkpoint is loaded; classifier head is replaced with one logit per effective class. Other supported choices are standard ResNet50 ImageNet, random ResNet50 and EfficientNet B0 ImageNet.
- Optional backbone freezing affects parameter gradients. Review train/eval modes for BatchNorm running statistics.
- AdamW optimizes head and backbone parameter groups, with separate learning rates. Scheduler supports warmup and cosine annealing.
- Masked focal loss uses binary cross-entropy on the known positions, focal factor based on predicted probability of the true class, alpha balance, and per-label weighting. Unknowns contribute no loss. Inverse positive-support weights reflect rare labels; currently the trainer computes weights from the full dataset, including held-out data, which should be changed to training-only for unbiased evaluation.
- Model logits are interpreted through sigmoid; standard threshold is 0.5. Metrics count known TP, FP, TN, FN and derive precision, recall, F1 and accuracy. Per-label metrics and positive-only evaluation are separate.
- In positives-only mode precision, specificity, accuracy and F1 cannot establish discrimination without known negatives. High positive recall can result from predicting all labels present.
- Validation and test splits are optional in code. If validation exists, the trainer can select best validation F1 or lowest validation loss in positives-only mode; if absent, it saves the last epoch. Test uses the chosen model if a test split is present.
- A configured seed alone does not demonstrate determinism. The reviewed source does not establish a complete RNG initialization strategy; reproducibility claims should be limited to preserved bucket assignment until code and tests verify seeds and backend behavior.
- Load only trusted checkpoints. The recorded torch.load warning is relevant: the current loader uses pickle-capable deserialization with weights_only=False behavior, so malicious checkpoints can execute code. Review a compatible safer weights-only loading contract. Missing classifier keys fc.weight/fc.bias are expected when replacing that head, but verify all other missing/unexpected keys rather than assuming any strict=False load is acceptable.

## 9. Persistent bucket registry and split snapshots

### 9.1 Registry location — exact answer

```text
$TRAINING_ROOT/bucket_registry/video_bucket_registry.json
```

With the local example:

```text
data/model_training/bucket_registry/video_bucket_registry.json
```

This is not under BUCKET_SNAPSHOT_DIR, not the database, and not a model checkpoint. The registry implementation lives in `lx_ai/ai_model_split/video_bucket_registry.py`; the allocator and scoring logic in `lx_ai/ai_model_split/video_bucket_allocator.py`. The loader coordinates the process.

Example JSON (illustrative, matching the observed video assignment):

```json
{
  "version": 1,
  "num_buckets": 5,
  "videos": {
    "video:1": 0
  }
}
```

Existing videos retain their original bucket IDs; new videos are allocated using scoring. New assignment takes frame counts, positive-label support, known negative support when present, and dataset spread into account. Assignment order prioritizes hard-to-balance videos. Mode depends on closed-world vs partial known negatives vs positives-only. All frames from the same video must stay together, even across dataset memberships. A video ID is a database-scoped identity; never reuse this registry with an unrelated DB just because its integer video IDs look the same. Neither this allocator nor non-null legacy examination checks alone guarantee distinct patients across different videos.

### 9.2 Bucket roles and integrity

For the configured policy:

| Bucket ID | Role |
| --- | --- |
| 0, 1, 2 | Training |
| 3 | Validation |
| 4 | Test |

A bucket is an assignment group, not a split percentage. Several buckets can be empty, especially when only a few independent videos exist. Three distinct videos are a necessary lower bound for three nonempty video-disjoint roles, not a guarantee of them. A fixed existing registry can put all three into one role. Examine the actual distribution and class coverage; do not move individual frames across roles.

Integrity checks:
- Every frame/frame_id appears in one bucket only.
- Each non-null old_examination_id belongs to one bucket only (secondary legacy check).
- Each video_id belongs to one bucket only (primary grouping check).
- Train/validation/test sample indices are mutually exclusive.

Preserve registry contents across runs for reproducible membership. Changing policy can change split roles even if bucket IDs remain unchanged. The source persists the mapping before later validation steps; a failed training run can still leave registry changes. Writes use temporary-file replacement but no demonstrated cross-process locking; coordinate parallel runs, back up registry, and do not silently reset it.

### 9.3 Snapshot contents

```text
$BUCKET_SNAPSHOT_DIR/<UTC_YYYYMMDD_HHMMSS>/
├── all_bucket_assignments.json
├── training_buckets.json
├── validation_buckets.json
├── test_buckets.json
└── run_metadata.json
```

Created when save_bucket_snapshot=true. The assignments are for the selected run rather than the entire historic registry; the role-list files show occupied buckets for the run, not necessarily every configured role ID. run_metadata contains dataset_ids and bucket_policy. In the actual one-video run, occupied train bucket 0; validation and test empty. Timestamp directory uses UTC with second resolution, so avoid simultaneous snapshot writes within the same namespace. The persistent registry remains independent of snapshot creation.

Inspect existing registry and snapshots without editing:

```bash
python -m json.tool "$TRAINING_ROOT/bucket_registry/video_bucket_registry.json"
ls -lt "$BUCKET_SNAPSHOT_DIR"
# Replace with the intended run ID:
SNAPSHOT="$BUCKET_SNAPSHOT_DIR/<RUN_TIMESTAMP>"
python -m json.tool "$SNAPSHOT/run_metadata.json"
python -m json.tool "$SNAPSHOT/all_bucket_assignments.json"
```

## 10. Output paths, artifacts and inspection

### 10.1 After a successful run

For dataset_uuid=sandbox_ds, backbone=gastro_rn50, labelset version 2, the recorded output tree is:

```text
<WORKING_DIR>/
├── training_postgres.log
└── data/
    ├── storage/
    │   └── <approved processed video storage>
    ├── frames/
    │   └── generated/
    │       └── video_1/
    │           ├── frame_<frame_pk>.jpg
    │           └── ...                  # one image per requested unique frame
    └── model_training/
        ├── checkpoints/
        │   └── RN50_GastroNet-1M_DINOv1.pth
        ├── bucket_registry/
        │   └── video_bucket_registry.json
        ├── buckets/
        │   └── 20261217_103130/         # observed snapshot
        │       ├── all_bucket_assignments.json
        │       ├── training_buckets.json
        │       ├── validation_buckets.json
        │       ├── test_buckets.json
        │       └── run_metadata.json
        └── runs/
            ├── dataset_sandbox_ds_reports/
            │   ├── data_validation_report.json
            │   ├── label_stats.csv
            │   └── exam_stats.csv
            ├── dataset_sandbox_ds_gastro_rn50_v2_multilabel.pth
            └── dataset_sandbox_ds_gastro_rn50_v2_multilabel_meta.json
```

### 10.2 Artifact meaning and persistence

| Artifact | Owner / contents | Retention and caveat |
| --- | --- | --- |
| Generated images | Media adapter; database PK filenames, image bytes | Reuse only with valid provenance, same generation and permissions. |
| Bucket registry | Allocator/registry; historical stable video assignments | Persistent, back up and namespace per database. |
| Bucket snapshot | training/bucket_snapshot.py; current assignments, occupied roles and policy | Record per run, timestamp-based. Not a complete checkpoint or whole registry backup. |
| Validation report JSON | data_validation/distribution_report.py; distribution, unknowns, split similarity and other statistics | Use for dataset acceptance, not clinical performance. |
| Label CSV | per-role/class counts and support | Review positive/negative/unknown counts. |
| Examination CSV | legacy exam distributions; missing examination IDs can use fallback grouping | Does not prove number of independent examinations/patients. |
| Model .pth | Selected model state_dict (last epoch if no validation) | Inference requires matching architecture, label order, preprocessing. |
| Model _meta.json | Configuration, labelset, effective label names/original indices, history, final standard test metrics, bucket policy and role/bucket sizes | Positives-only results may not all be persisted; inspect actual keys. |
| training_postgres.log | Execution and diagnostic output via tee | Restricted access; contains internal paths/IDs; tee overwrites same filename. |

Same dataset_uuid/backbone/labelset-version combination can overwrite existing model and metadata, and the same dataset_uuid can overwrite reports. Use an intentional unique experiment identifier and protected log destination. Model artifacts are not automatically registered in Endoreg DB or deployed to inference.

```bash
ls -lh "$RUNS_DIR"
find "$FRAME_MATERIALIZATION_OUTPUT_ROOT" -type f -name '*.jpg' | wc -l
find "$FRAME_MATERIALIZATION_OUTPUT_ROOT" -type f -name '*.jpg' -size 0 -print
ls -lh "$TRAINING_ROOT/bucket_registry/"
ls -lt "$BUCKET_SNAPSHOT_DIR"
python -m json.tool "$RUNS_DIR/dataset_sandbox_ds_gastro_rn50_v2_multilabel_meta.json"
python -m json.tool "$RUNS_DIR/dataset_sandbox_ds_reports/data_validation_report.json"
```

The global image count can include earlier runs; compare against the expected selected frame IDs for the specific run, not only total count. Check image decoding and output ownership. Do not load unknown .pth files merely to inspect them.

## 11. Validated execution and example development run

### Production and multi-video validation

The project maintainer confirms successful development and production execution, including training across multiple datasets containing multiple videos, and reports that the tests and validation checks have passed. The general workflow supports multi-dataset selection, multi-label targets, configurable architectures and label semantics, PTS-first materialization with compatible fallback, and stable video-grouped splits. The one-video run below is a documented example of the same architecture, not a description of its full validated scope. The numerical results below refer only to that example; no numerical results from separate production experiments are invented.

Source: user-provided 17 December 2026 terminal log (prototype 0.1.5). No inference beyond the recorded evidence is needed.

| Stage | Observed result |
| --- | --- |
| PostgreSQL | localhost port 5432 accepting; active Django vendor PostgreSQL; development settings. |
| Django check | One endoreg_db.W001 warning: CELERY_BROKER_URL missing for enabled asynchronous jobs. Direct training still ran. |
| Runtime paths | All required paths valid; optional CSV path missing. LEGACY/SQLite settings not the active data source. |
| Data selection | dataset 2, labelset id=2 version=2, dataset_uuid sandbox_ds. |
| Temporal sampling | 35,712 input annotations → 304; 33,860 unique annotated frames → 259; 40 sequences, 1 video. |
| Reduction | annotations 99.15%; unique frames 99.24%. |
| Materialization | 304 annotation requests; development plaintext video=1; content-integrity check logged as verified; scoped FileSystemStorage active. |
| Split consistency | Frame, video, and disjointness PASS. No non-null examination IDs to check. |
| Selected labels | 3 effective classes: label IDs 4, 6, 12. |
| Annotation rows | 304 sampled positive rows, zero known negative rows in summary. |
| Persistent registry | 1 existing video, 0 new; video 1 assigned bucket 0. |
| Final split | Train 259 (100%), validation 0, test 0. |
| Snapshot | 20261217_103130. |
| Backbone | GastroNet checkpoint loaded; fc.weight and fc.bias ignored. |
| Training | Epoch 1 loss 0.0035; epoch 2 displayed 0.0000; validation disabled. |
| Model selection | Last epoch, no validation. |
| Test | Skipped, no test split. |
| Outputs | Model .pth and _meta.json reported saved. |

### 11.1 Label support in the 259 selected frames

| Effective label index | Label ID | Name | Positive frames | Negative frames | Unknown |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | 4 | water_jet | 9 | 0 | 250 |
| 1 | 6 | instrument | 191 | 0 | 68 |
| 2 | 12 | outside | 20 | 0 | 239 |
| Total label positions | | | 220 | 0 | 557 |

304 annotation rows are not 304 distinct final known-positive frame/label positions. Sampling happens before final labelset filtering and rows may duplicate frame/label pairs; the exact reasons for the difference were not recorded. There are 777 frame-label positions, 220 known positives and 557 unknowns. At least 39 of 259 samples have no known label because even if all 220 known-positive positions belong to different frames, only 220 frames can be supervised. Check actual all-masked samples and exclude or properly handle them. The 259 unique exams shown in the distribution report are a fallback for missing legacy exam IDs, not evidence of 259 separate examinations.

### 11.2 Interpreting this particular example

In this particular development run, PostgreSQL retrieval, temporal sampling, verified plaintext materialization, video bucket allocation, leakage checks, both training epochs and saving the model and reports succeeded. Since it used only one video, the registry placed all selected frames in bucket 0; there were no validation or test samples for this example. The training loss applies to the known target positions and 0.0000 is the rounded value printed in the log. It is not a reported test metric. Production and other multi-video runs can populate train, validation and test splits according to their actual independent video assignments and label support.

Celery W001 is a warning for asynchronous job dispatch, not a blocker for the synchronous execution. A diagnostics table showing Exists=no for DB host/port/name is not evidence that the database is missing; those values are strings, not filesystem paths. The actual connection and successful queries are the relevant checks.

## 12. Source-file responsibilities

Paths below are relative to the repository root. Files are grouped by their responsibility so new developers can find the implementation for any failing stage. The archived source was reviewed statically; this is not a claim that the external dependency's entire codebase was included.

| File / group | Purpose and technical contract |
| --- | --- |
| lx_ai/run_training.py | Chooses settings, initializes Django, reads YAML, logs resolved runtime, runs path validation and selects training function. Django startup occurs at import time in this version. |
| lx_ai/settings/config.py | Environment configuration and path/password-file resolution; Django-prefixed settings. |
| lx_ai/settings/settings_base.py | Shared apps, path roots and settings; developer diagnostics, directory creation, media layout. |
| lx_ai/settings/settings_dev.py | Explicit PostgreSQL dev credentials; enables narrowly restricted dev plaintext handling. |
| lx_ai/settings/settings_prod.py | Deployment DB settings, protected MEDIA_ROOT precedence, no plaintext exception. |
| lx_ai/settings/settings_test.py | Isolated test environment, in-memory SQLite, test-generated runtime directories and cleanup. |
| lx_ai/ai_model_config/config.py | Typed training configuration, sampling, materialization, bucket policy and path validation. |
| lx_ai/ai_model_config/train_sandbox_postgres.yaml | Selection and training config, editable experiment values. |
| lx_ai/integrations/endoreg_db/contracts.py | Repository, labelset, media materializer and processed-video provider interfaces. |
| lx_ai/integrations/endoreg_db/dto.py | Stable annotation, frame, label and labelset transfer shapes. |
| lx_ai/integrations/endoreg_db/exceptions.py | Integration-specific exception boundary. |
| lx_ai/integrations/endoreg_db/database/repository_factory.py | Selects ORM repository and verifies actual database vendor. |
| lx_ai/integrations/endoreg_db/database/django_repository.py | Queries explicit dataset membership and versioned labelsets, defers large video timeline metadata, maps rows, translates DB failures. |
| lx_ai/integrations/endoreg_db/database/mappers.py | ORM-to-DTO mapping, metadata and frame coordinates. |
| lx_ai/integrations/endoreg_db/database/postgres_repository.py and sqlite_repository.py | Backend-named repository implementations built on Django ORM. |
| lx_ai/integrations/endoreg_db/database/legacy_sql.py | Retained old direct SQL logic; not the modern default ORM path. |
| lx_ai/integrations/endoreg_db/media/frame_materializer.py | EndoRegDBMediaAdapter forwards materialization options to bridge. |
| lx_ai/integrations/endoreg_db/media/encryption_adapter.py | Adapter for scoped plaintext processed-video access. |
| lx_ai/integrations/endoreg_db/media/legacy_bridge.py | Approval, plaintext-development restriction, artifact hash, scoped storage, encrypted path handling, per-video extraction and annotation path mapping. |
| lx_ai/utils/db_loader_for_model_input.py | Compatibility facade for fetching annotations and labelsets; routes to repository. |
| lx_ai/utils/data_loader_for_model_input.py | End-to-end data acquisition, temporal sampling, materialization, dataset building, allocation and integrity. |
| lx_ai/utils/data_loader_for_model_training.py | Build frame vectors/metadata, path resolution/remapping, label filtering and legacy JSONL support. |
| lx_ai/utils/frame_materializer.py | Injects materializer, validates returned annotation mapping, attaches resolved_frame_path. |
| lx_ai/utils/endoregdb_encrypted_frame_bridge.py | Legacy import compatibility facade for refactored media code. |
| lx_ai/utils/temporal_frame_sampler.py | Group/order frames, detect sequences, select based on spacing and rarity; preserve zero-based coordinates and multilabel annotation rows. |
| lx_ai/utils/path_diagnostics.py | Runtime/config/DB diagnostics and path gates; optional path warnings. |
| lx_ai/utils/production_verification.py | Standalone deployment/preflight utility including bounded sample media checks and optional extraction. |
| lx_ai/utils/logging_utils.py | Formatting and helper functions for diagnostics. |
| lx_ai/ai_model_dataset/dataset.py | Dataset specs, PyTorch datasets, image preprocessing and masks. |
| lx_ai/ai_model_split/bucket_hash.py | Stable deterministic hash helpers. |
| lx_ai/ai_model_split/bucket_splitter.py | Bucket policy and assignment-to-role split indices. |
| lx_ai/ai_model_split/video_bucket_allocator.py | Scoring, grouping and stable allocation of newly seen videos. |
| lx_ai/ai_model_split/video_bucket_registry.py | Persistent versioned JSON registry loading/saving. |
| lx_ai/ai_model_split/bucket_integrity_checker.py | Frame/exam/video leakage checks. |
| lx_ai/ai_model_split/split_sanity_checker.py | Disjointness and split index consistency checks. |
| lx_ai/training/bucket_logic.py | Helper calculations for bucket handling. |
| lx_ai/training/bucket_snapshot.py | Timestamped snapshot directory and JSON files. |
| lx_ai/data_validation/distribution_report.py | Per-split labels, support, differences and examination distribution, JSON/CSV outputs. |
| lx_ai/ai_model/model_backbones.py | Supported model builder, checkpoint handling, head and optimizer-group setup. |
| lx_ai/ai_model/model_gastronet_resnet.py | GastroNet ResNet construction. |
| lx_ai/ai_model/losses.py | Masked focal loss and class weights. |
| lx_ai/ai_model_matrics/metrics.py | Standard and positive-only metrics. Directory spelling is the actual repository name. |
| lx_ai/ai_model_training/trainer_gastronet_multilabel.py | Dataset orchestration, reports, model/optimizer, epochs, selection, evaluation, weights and metadata. |
| lx_ai/admin.py, apps.py, main.py, models/, views/, migrations/ | Minimal/legacy Django package scaffolding; not a separate active training pipeline or owner of Endoreg DB schema. Package __init__.py files expose package interfaces/markers. |
| manage.py, config/settings.py, config/urls.py, config/asgi.py, config/wsgi.py | Django source-checkout project setup and entry points. |

### 12.1 Developer scripts (not routine production training)

| File | Use / caution |
| --- | --- |
| lx_ai/scripts/prepare_runtime_assets.py | Prepare runtime assets/checkpoint; validate source/checksum rather than trusting every download. |
| lx_ai/scripts/import_csv_sqlite.py | Historical CSV-to-SQLite import utility; review current schema and use isolated DB. |
| lx_ai/scripts/import_external_dataset.sql | Historical database import SQL, schema-specific and mutating. Do not execute blindly against production. |
| lx_ai/scripts/materialize_missing_frames_remap.py | Legacy remapping/debug utility; may create black placeholder images. Never train/evaluate on synthetic placeholders as if real frames. |
| lx_ai/scripts/split_video1_by_old_exam.py | Historical dataset/examination repair utility; mutates identities/grouping. Not a normal training startup step. |
| scripts/inspect_dataset_import_schema.py | Schema inspection; check actual output before sharing. |
| scripts/inspect_dataset_import_details.py | Detailed import diagnostics; may print sensitive records/paths. |
| scripts/prepare_dev_video_timeline.py | Development fixture timeline helper present in current source archive; use only approved local fixtures and inspect mode, no invented production provenance. |
| compare_buckets.py | Developer compare utility for bucket assignments. |
| pyproject.toml, uv.lock | Dependency/build/test contract and resolved lock. |
| .github/workflows/ci.yml, publish.yml | CI and publishing workflow; verify triggers and credentials before releasing. |
| docs/, diagram/, README.md | Developer documentation, architecture diagrams, overview. |

## 13. Testing, coverage and regression contracts

### 13.1 Run the complete test suite

From the repository root in the verified Python environment. Automated tests are intended to use isolated test settings rather than the development PostgreSQL database or production credentials. Do not set DJANGO_SETTINGS_MODULE to a production settings module for normal unit tests. Inspect settings_test.py and conftest.py for initialization and safety checks.

```bash
# Deterministic sequential debugging with full contract messages and tracebacks
set -o pipefail
python -m pytest tests/ -o addopts="" -vv -s --color=yes --tb=long -ra \
    2>&1 | tee test_sequential.log
```

Repository-configured execution:

```bash
python -m pytest tests/ --color=yes -ra
```

The archived pyproject defaults include xdist (-n auto, loadscope), coverage of lx_ai, terminal/XML coverage reports and a 70% coverage gate. Running with -o addopts="" suppresses those defaults, which is useful for focused diagnosis but does not replace the configured coverage run.

```bash
# Full coverage, including HTML output, with repository defaults
python -m pytest tests/ --cov=lx_ai --cov-report=html --color=yes -ra
# Open locally:
firefox htmlcov/index.html

# Individual contracts:
python -m pytest tests/integrations/endoreg_db/ -o addopts="" -vv -s --color=yes
python -m pytest tests/utils/test_frame_materializer_bridge.py -o addopts="" -vv -s --color=yes
python -m pytest tests/utils/test_temporal_frame_sampler.py -o addopts="" -vv -s --color=yes
python -m pytest tests/integration/test_training_pipeline_smoke.py -o addopts="" -vv -s --color=yes
```

Color contract: PASS green, FAIL red, expected failure/skip/unexpected pass/incomplete yellow, test contract description and duration, final counts and exit status. Reporter is registered in the terminal-owning process when using xdist. Collection errors also need attention. Test settings create isolated, process-owned runtime roots where required and announce cleanup; custom cleanup targets only those directories, not development/production roots. Ordinary pytest temporary directories have their own retention behavior and forced termination can prevent cleanup; do not generalize cleanup guarantees to all /tmp files. Never delete a shared runtime root to fix a test.

### 13.2 Current test file map

All paths in this table start with tests/.

| Test file | Coverage contract |
| --- | --- |
| ai_model/test_losses.py | Focal loss, masking and class weights. |
| ai_model_config/test_training_config.py | Typed config/defaults/path validation, bucket and selection rules. |
| ai_model_dataset/test_dataset_spec.py | Dataset spec and target/path dimension contracts. |
| ai_model_matrics/test_metrics.py | Standard and positives-only metrics. |
| ai_model_split/test_bucket_hash.py | Hash stability and bucket bounds. |
| ai_model_split/test_bucket_integrity_checker.py | Frame/exam/video grouping invariants. |
| ai_model_split/test_bucket_splitter.py | Role assignment and valid bucket split mapping. |
| ai_model_split/test_split_sanity_checker.py | Disjoint/consistent indices. |
| ai_model_split/test_video_bucket_allocator.py | Allocation/scoring, stable existing assignments, video grouping. |
| ai_model_split/test_video_bucket_registry.py | Registry persistence, invalid inputs and bucket compatibility. |
| data_validation/test_distribution_report.py | Label and split reports. |
| integration/test_training_pipeline_smoke.py | Entry orchestration smoke using stubbed training artifacts; not an actual full GPU/CPU training integration test. |
| integrations/endoreg_db/test_django_repository.py | ORM repository queries, deferring metadata, chunked reads, label order, error translation. |
| integrations/endoreg_db/test_mappers.py | Mapping normalization, video/frame metadata, zero-based values, invalid inputs. |
| integrations/endoreg_db/test_repository_factory.py | Valid backend selection, aliases and disagreement rejection. |
| training/test_bucket_logic.py | Bucket helper logic. |
| training/test_bucket_snapshot.py | Snapshot artifact structure/content. |
| utils/test_data_loader_for_model_training.py | Dataset building and label/path behavior. |
| utils/test_db_loader_for_model_input.py | Loader facade and repository routing. |
| utils/test_endoregdb_encrypted_frame_bridge.py | Bridge contracts and encryption-header behavior; not comprehensive real encrypted-video E2E. |
| utils/test_frame_materializer_bridge.py | Injected adapter, multilabel path reuse, config forwarding and failure propagation. |
| utils/test_frame_materializer_debug_limit_contract.py | Debug-limit contract. |
| utils/test_generated_frame_layout_contract.py | Generated frame layout. |
| utils/test_materialized_frame_path_priority_contract.py | Materialized path priority, includes historical expected-failure marker to reassess. |
| utils/test_path_diagnostics.py | Runtime diagnostic behavior. |
| utils/test_runtime_storage_paths.py | Storage path contracts. |
| utils/test_settings_prod_media_root_contract.py | Production media root contract. |
| utils/test_temporal_frame_sampler.py | Sampling, zero-based coordinates, multilabel preservation, spacing, determinism and legacy compatibility. |
| conftest.py | Test initialization, isolation, reporting and lifecycle; not a test module itself. |

### 13.3 Validated test status and ongoing regression coverage

The maintainer confirms that the tests and production validation have passed after the refactoring and dependency integration work. The archive review also parsed 104 Python files without syntax errors and found 28 test modules (298 test functions before parametrization). Focused pure-Python checks for zero-based/multilabel sampling, registry round trip, hashing and integrity passed in the review environment. The earlier test failures in the conversation were historical debugging results, not the current reported status.

To preserve the working system when changing code, dependency versions or deployment configuration, maintain regression coverage for the following scenarios. This list is a maintenance checklist, not a statement that these scenarios failed in production or that the confirmed validation was incomplete.

| Priority | Regression scenario to retain or extend |
| --- | --- |
| P0 | Real PostgreSQL isolated test schema: current ORM membership, actual models/migrations and labelset version, with multiple videos and known positives/negatives. |
| P0 | Real encrypted and plaintext MP4 fixtures: dev plaintext allowed only with all guards; dev encrypted requires valid key; prod plaintext exception disabled; wrong/missing keys and tampering fail; storage restored on exceptions. |
| P0 | Canonical PTS identity: synthetic approved variable-rate and fixed-rate media, different time bases/offsets, stale hash/metadata, exact mapped frame PK and pixel identity. |
| P0 | Partial cache hit and overwrite modes, missing/zero-byte/corrupted image, generation mismatch, streamed and fallback extraction with requested identity and cached output accounting. |
| P0 | Temporary plaintext failure during materialization/write; verify cleanup and protection. |
| P0 | Real minimal CPU train/val/test run with at least three independently grouped videos, known positives and negatives, actual artifact load, stable effective class order and metrics. |
| P1 | Conflicting/null/duplicate annotations, multiple datasets sharing frames, all-unknown samples, labels filtered out after sampling. |
| P1 | Train-only class weights, true patient/examination grouping where required, no held-out labels influencing model tuning. |
| P1 | Correct positive-only metrics persistence, seed behavior, backbone BatchNorm freeze semantics, scheduler boundary cases. |
| P1 | Registry failure/atomicity/concurrency, database namespace isolation, bucket-policy changes, timestamp collisions and unique output names. |
| P1 | JSONL/SQLite supported-mode tests or explicit disabling/documented limitations; avoid pretending parity with verified PostgreSQL. |
| P1 | Clean installed-wheel smoke, compatible dependency matrix, production settings/API import contracts, safe sdist contents. |

The archive coverage settings omit run_training.py, data_loader_for_model_training.py, db_loader_for_model_input.py and model_backbones.py from the coverage metric. A passing 70% gate is therefore not equivalent to covering every central execution path.

## 14. Troubleshooting and deployment review

| Symptom | Diagnosis / action |
| --- | --- |
| ModuleNotFoundError endoreg_db.services.media.export_policy | Active Endoreg DB API checkout differs from the LX-AI bridge expectation. Inspect imported module root, branch/hash and dependency API. Use a compatible revision; do not bypass media readiness. |
| ModuleNotFoundError lx_dtypes.models.contracts.study_vocabulary | New Endoreg DB imports a contract not in old lx-dtypes. Check versions and source paths; resolve whole compatibility matrix. |
| uv resolution fails Torch 2.5.1 vs 2.11.0 | Incompatible pinned dependencies. Align deliberately and regression-test; not fixed by just upgrading lx-dtypes or forcing lock. |
| devenv shell missing Nix store derivation | Environment-cache/build issue, not evidence of broken training code. Rebuild according to local devenv/Nix setup, preserving project files and lock. |
| KeyError DEV_DB_PASSWORD | Dev named settings require direct password value. Export securely from authorized file, or update settings intentionally with a test. |
| Missing runtime terminology path | Provision actual approved runtime topology. Test environment should provision only isolated fixture directories. |
| no such table endoreg_db_imageclassificationannotation during unit tests | Test accidentally hits real ORM without schema. Inject adapter/repository for a unit contract; use isolated migrated test DB for genuine ORM test. |
| PostgreSQL unreachable or auth error | pg_isready is just availability, verify actual Django connection and approved credentials/host. |
| Empty dataset / missing labelset | Check M2M rows, exact IDs/version, valid frame/video links, positive label overlap. |
| Master key required | Correct encrypted storage key/service permissions, or qualifying local plaintext dev path; never weaken production validation. |
| Time base differs / missing PTS evidence | Check artifact generation, content hash, native ffprobe mapping and persisted coordinates. Reconcile only through approved data workflow. |
| Missing generated frame file / stale DB path | Verify selected frame PKs and materializer mapping, cache lifecycle, output permissions; resolved paths override stale DB frame path. |
| Missing checkpoint | Confirm runtime path, actual file type, trust and compatibility. |
| torch.load warning | Trust only validated provenance, review safer loading compatibility. |
| One video, empty validation/test | Add independent videos and balance support using preserved registry policy. The trainer permits training-only smoke runs. |
| Extremely small loss on positives-only data | Not evidence of classification accuracy. Verify actual known negatives, masks, support and independent evaluation. |
| CELERY_BROKER_URL warning | Configure authorized broker for asynchronous jobs; direct sync run shown completed without it. |
| Diagnostics Exists=no for DB host/port | Not a filesystem path; inspect active database vendor and connection instead. |

Maintenance considerations for future changes (source-review observations and engineering recommendations, not reports of failing production runs):
- Required path checks may only recognize the postgres alias for password-file validation, not postgresql; verify credentials separately. Path existence is not always a file-type/readability/writeability check.
- Startup creates some runtime directories before validation. Avoid unintended roots; authoritative deployment configuration matters.
- Registry and artifact saves are shared mutable state; protection, provenance, race handling and overwrite policy need explicit controls.
- Data selection and sampling can retain all-masked examples and count duplicate/conflicting labels; review annotations rather than inventing negatives.
- Full-dataset class weights can leak evaluation information; calculate on train only for production validation.
- Freeze/seed/positive-only metrics need follow-up code/tests as noted above.
- Source reports may conflate missing legacy examination IDs with per-frame fallback grouping; validate true patient/examination boundaries.
- Preserve production media-security and API contracts when upgrading Endoreg DB or lx-dtypes; use the validated dependency combination for reproducible runs.

## 15. Release and maintenance checklist

The earlier publishing history distinguishes the original prototype, the refactor beta and the integrated prototype. The 0.1.5 wheel and sdist were built from committed source in an isolated directory and uploaded successfully. The earlier 0.2.0b1 sdist was about 95 MB; isolated 0.1.5 sdist was about 473 KB, showing why archive inspection matters. PyPI versions are immutable releases; do not try to upload changed files under an existing version. Keep refactor history and stable prototype release links in README.

For future release preparation, after choosing a new version and committing only intended LX-AI files:

```bash
git status --short
git diff --cached --name-only
git log -1 --oneline
grep -n '^version' pyproject.toml
# Verify dependency/migration compatibility, tests and docs before building.
# Use an isolated committed source snapshot, excluding local dependency repos.
RELEASE_BUILD_DIR="$(mktemp -d)"
git archive --format=tar HEAD -- . ':(exclude)libs' | tar -xf - -C "$RELEASE_BUILD_DIR"
uvx --python 3.12 --from build pyproject-build "$RELEASE_BUILD_DIR" \
    --outdir "$RELEASE_BUILD_DIR/dist"
ls -lh "$RELEASE_BUILD_DIR/dist"
uvx --python 3.12 twine check "$RELEASE_BUILD_DIR/dist/"*
```

Inspect archive contents with unzip -l and tar -tzf (or Python zipfile/tarfile), including tracked documentation/configs for accidental secrets, databases, clinical data, checkpoints and dependency archives. The wheel configuration packages lx_ai only; root Django config is not included in that wheel. The sdist includes more tracked configuration/docs. Confirm metadata and clean-install behavior. Use explicit versioned filenames for authorized release upload; never indiscriminately upload all old dist files. Do not commit unrelated local DBs, ZIPs, logs, credentials or modified dependency gitlinks unless intentionally reviewed.

### Production onboarding and change-validation checklist

- [ ] Capture actual LX-AI and dependency commits, installed version matrix, lock hash and active settings; verify supported imports.
- [ ] Confirm real database migration state, dataset membership, dataset type/active state, correct versioned labelset and label quality.
- [ ] Verify approved processed artifacts, canonical PTS, storage/key permissions and representative real extraction.
- [ ] Confirm sampled target support, no false placeholders, complete file mapping, clear all-masked/conflict policy.
- [ ] Confirm preserved registry, appropriate independent video/patient separation and meaningful nonempty evaluation splits.
- [ ] Confirm train-only statistics, suitable scheduler/epochs, validated seed handling, trusted checkpoint and measured inference metrics.
- [ ] Run the regression tests on the actual dependency combination when deploying an updated version.
- [ ] Archive model, metadata, report, snapshot, registry identity and sanitized logs; verify files can be read under deployment policy.
- [ ] Review model performance with relevant domain/evaluation owners before any production inference use.
- [ ] Keep operational deployment, database migrations, media approval and model promotion separate from this training command.

**Validation record:** The project maintainer confirms successful development and production runs, including multiple datasets and multiple videos, and passing validation/tests. The detailed example log documents one development execution. The source-traced instructions, configuration options and maintenance checks in this handbook support onboarding and future regression prevention. No source code, Git branch, PyPI release, database, model or clinical media was changed in preparing the documentation.


## 16. Running LX-AI as a Luxnix Service

LX-AI can run as a production service on Luxnix-managed NixOS
machines using the existing PostgreSQL database, protected media
storage, encryption configuration and pretrained model checkpoint.

### 16.1 Example: Enable LX-AI on gc-09

Open the following file in the Luxnix repository:

```text
ansible/inventory/host_vars/gc-09.yml
```

Add `endoreg-client.lxAi` to the existing host roles and configure
the protected media directory:

```yaml
host_roles:
  custom_packages.baseDevelopment: "true"
  endoreg-client.defaultCenterKey: "university_hospital_wuerzburg"
  endoreg-client.lxAi: "true"

host_services:
  luxnix.lxAiLocal.runtime.protectedDataDir: '"/var/lib/lx-annotate/data"'
```

Preserve all other host configurations.

The Endoreg client role must already be enabled, either directly
or through inherited configuration.

This follows the existing LX-AI configuration on gs-02.

### 16.2 Relevant Luxnix files

| File | Purpose |
|---|---|
| `ansible/inventory/host_vars/<hostname>.yml` | Enable LX-AI for the target machine |
| `modules/nixos/roles/endoreg-client/lx-ai.nix` | Configure repository branch, database and pretrained checkpoint URL |
| `modules/nixos/services/lx-ai-local/default.nix` | Implement the training service |
| `modules/nixos/services/lx-ai-local/runtime-paths.nix` | Configure storage and training output paths |

### 16.3 Generate and deploy the configuration

From the Luxnix repository:

```bash
devenv tasks run autoconf:check

devenv tasks run autoconf:generate

nix eval '.#nixosConfigurations.gc-09.config.services.luxnix.lxAiLocal.enable'
```

Expected result: `true`.

Review the generated changes before deployment.

```bash
devenv shell check-connectivity gc-09

devenv shell safe-switch gc-09
```

### 16.4 Start training manually

Enabling LX-AI installs the service but does not automatically
start training. The service is intentionally configured with
`Type = "oneshot"` and `wantedBy = [ ];`.

Connect to the configured machine:

```bash
ssh gc-09
```

Start training:

```bash
sudo systemctl start --no-block lx-ai-boot.service
```

Monitor the logs:

```bash
sudo journalctl -u lx-ai-boot.service -f
```

Check the service status:

```bash
systemctl status lx-ai-boot.service
```

Verify successful completion:

```bash
systemctl show lx-ai-boot.service -p Result -p ExecMainStatus
```

Expected result:

```text
Result=success
ExecMainStatus=0
```

An inactive service after successful completion is normal.

### 16.5 Training configuration and outputs

The service uses:

```text
/var/endoreg-service-user/lx-ai/lx_ai/ai_model_config/train_sandbox_postgres.yaml
```

Modify this YAML in the LX-AI source repository to select the
datasets, labelset, model architecture, sampling parameters,
bucket policy and training hyperparameters.

| Artifact | Location relative to `/var/endoreg-service-user/lx-ai/` |
|---|---|
| Environment configuration | `.env.systemd` |
| Generated frames | `data/frames/generated/` |
| Pretrained checkpoint | `data/model_training/checkpoints/` |
| Trained models and reports | `data/model_training/runs/` |
| Bucket snapshots | `data/model_training/buckets/` |
| Persistent bucket registry | `data/model_training/bucket_registry/video_bucket_registry.json` |

The service automatically prepares the repository, dependencies,
runtime environment and pretrained checkpoint before launching
training.

The same procedure applies to gs-02 and other Luxnix machines
where LX-AI has been enabled.
