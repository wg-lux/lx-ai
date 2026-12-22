
# lx-ai

A PyTorch-based training framework for multi-label classification of
gastroenterology endoscopic images and frozen language model embeddings.

Designed for research and service-based workflows, with a strong
emphasis on data integrity, reproducibility, secure media access,
modular architecture and flexible data sourcing.

The framework provides an end-to-end pipeline covering:

- Configuration and runtime initialization
- Database integration
- Annotation retrieval
- Temporal frame sampling
- Secure frame materialization
- Dataset construction
- Label processing
- Dataset validation
- Reproducible split generation
- Model training
- Evaluation
- Model export
- Reporting and diagnostics

---


## Text active learning with a frozen language model

Run `lx-ai-text` on a dedicated Linux CPU worker. Use `--cpus` to cap the
available CPU budget. This command fits a fresh multilabel linear classifier
on embeddings from the selected language model. Prepare embeddings offline
with the approved frozen encoder and pooling recipe. The command never
downloads models, reads report text or modifies the encoder.

Mount a read-only, immutable research snapshot at `/inputs/text` and a private
writable volume at `/outputs`. Both require encrypted storage. The operator
must independently verify authorization, anonymization review, clinician
label provenance and subject assignment before mounting. Treat embeddings,
weights and record IDs as sensitive. Never supply live application storage,
encrypted FileField blobs or identifiable metadata.

The input snapshot contains two files.

- `embeddings.safetensors` contains one finite float32 matrix named
  `embeddings`, with one row per record in manifest order.
- `round.json` follows the strict [Round contract](lx_ai/training/text.py).
  To inspect its JSON Schema, run
  `python -c 'from lx_ai.training.text import Round; import json; print(json.dumps(Round.model_json_schema()))'`.
  Provide stable, nonclinical codes for `model` (including encoder revision
  and pooling recipe), `dataset` and ordered `labels`. Supply a positive
  `round`, the file digest in `embeddings_sha256`, `epochs`, `batch_size`,
  `learning_rate`, `selection_budget`, `seed` and ordered `records`.

Each record has an immutable revision UUID in `record` and an opaque subject
UUID in `group`. Keep groups disjoint across splits. The `train`, `validation`
and optional `test` splits require `source` equal to `clinician_reviewed`
and ordered `targets` containing 0, 1 or null for unknown. Each label needs
both positive and negative training evidence. Use `source` equal to
`unlabeled` and null `targets` in the optional `pool`.

The lowest validation loss selects the epoch. Loss is binary cross entropy
over known judgments. Scores use a 0.5 probability threshold. Freeze the
test set across rounds and reserve it for final evaluation. The holdout
digest covers the dataset code, ordered labels, test revision IDs, groups
and judgments. It relies on upstream immutable revision assignment.

Each run writes a private directory under `/outputs`. Keep `head.safetensors`
and `review-queue.json` on the worker. The queue contains only pending IDs,
ranked by mean absolute distance to 0.5 across labels. Send the most uncertain
records through authorized human review before preparing the next training
snapshot. No prediction becomes a label. Open only the aggregate
`training-summary.json` in LX-Annotate after local disclosure review. Its
presence marks a completed run. The selected count measures shortlisted
records, independent of how many labels clinicians later confirm.

## Independent GPU jobs on LuxNix

[The Job renderer](cluster/job.nix) targets the dedicated training nodes in
LuxNix's Kubernetes deployment. Each Job runs one LX-AI training configuration
on one GPU. Scale independent experiments by scheduling separate Jobs with
distinct, versioned configurations. Keep concurrency within the GPU quota and
the measured read capacity of PostgreSQL and the input volume. This entrypoint
does not consume Celery deliveries, run on the stateless atomic compute pool,
share gradients across hosts or promote models.

### Deploy an approved training job from LX-Annotate

On the LX-Annotate host, add `(import ./cluster/deploy.nix approvedTraining)`
to the NixOS module imports alongside the LuxNix approved-job module.
Define `approvedTraining` in the site configuration with the following fields.

- `target = "local"` selects this host by its Kubernetes hostname label.
  For `target = "remote"`, supply the approved server label in `remoteNode`.
  Both require a dedicated GPU node and an explicit `job.cpus` allocation.
- `job` contains the renderer arguments below. Supply immutable reviewed
  inputs. Use `kubeconfigFile` for the protected runtime credential path
  with verified server TLS and client certificates. Never put its contents in Nix.
- `api` supplies `centerId`, a fresh canonical `jobId` UUID and the restricted
  LX-Annotate `socketGroup`. Keep the Job until approval is retired and
  audit evidence is reconciled. Deletion while enabled permits resubmission.

Use the authenticated LX-Annotate session at
`/endoreg-api/settings/application/model_training/lx-ai/<center_id>/<job_id>/`.
GET checks status. POST with CSRF protection and no body deploys the approved
Job. On the model training page, enter the center ID and approval UUID, check
the status and start only a ready job. After a timeout, check the status before
another submission. Only the submitting actor can monitor an
accepted Job. Neither operation takes addresses, credentials or job overrides.
The operator provisions the cluster and admission policy separately.

For an isolated CPU-only local run with the same approved mounts and production
settings, set `device: cpu`, disable BF16 and run `lx-ai --device cpu`.
Use `--cpus` to reserve capacity for other workloads. Without that ceiling
the trainer uses its CPU affinity capped by the visible cgroup v2 quota.
Each configured loader worker consumes one slot. PyTorch uses the remaining
threads. The GPU profile fails on missing CUDA and never switches to CPU.

### Build and render

Use a site-approved, digest-pinned Linux Python 3.12 base with uv, CUDA driver
compatibility and the native libraries required by Torch and OpenCV. The
[Containerfile](cluster/Containerfile) installs the locked project without
development groups. Run from a reviewed checkout with the site's image
reference in `RUNTIME_IMAGE` and the target build tag in `TRAINER_IMAGE`.

```sh
podman build --build-arg RUNTIME_IMAGE="$RUNTIME_IMAGE" -f cluster/Containerfile -t "$TRAINER_IMAGE" .
```

Pass the published trainer digest as `image` to the Nix function. The other
required arguments are the namespace, two ConfigMap names (`runtimeConfig`,
`trainingConfig`), a Secret name (`credentials`) and distinct encrypted PVC
names (`inputs`, `outputs`). Render an attribute set supplied by the site
with the command below. The result uses generateName for independent runs.

```sh
nix-instantiate --eval --strict --json --expr "import ./cluster/job.nix (import $SITE_JOB_ARGS)"
```

Use an absolute Nix file path for `SITE_JOB_ARGS`. Inspect the result before
submission. The renderer never contacts the cluster. It reserves a dedicated
GPU, one CPU and 32 GiB by default. Override `cpus`, `memory` and
`deadlineSeconds` for the node pool. The default deadline is 24 hours.

### Provision each job

- Supply non-secret Django database host, port, user, name and a provisioned
  Endoreg `LX_RUNTIME_ROOT` through the runtime ConfigMap. Use a center-scoped
  read-only database role. Restrict network access to authorized services.
  Configure trusted CA and client authentication through site provisioning.
  PostgreSQL uses `verify-full`. The Secret provides `password` and
  `django-secret-key`. Never provision master keys in this image or manifest.
- Mount a frozen input snapshot at `/inputs`. Provide `checkpoints/`,
  `frames/` and `bucket_registry/video_bucket_registry.json`. Mount only
  independently verified, approved processed frame images and trusted offline
  weights on encrypted storage. The training reader expects directly readable
  research inputs. Never point it at raw media, protected FileField ciphertext
  or a live clinical storage tree. Use the existing frame path remapping
  settings when the approved mount differs from the original directory.
- Verify patient-separated split membership and snapshot provenance outside
  the Job. The frozen registry protects existing video assignments. It cannot
  establish patient separation or bind a frame to an immutable media revision.
  Reconcile conflicting human labels before submission. The reviewed query
  uses the shared Endoreg frame selection and approved video predicates.
- Supply a complete `training.yml` in the training ConfigMap. Apply the
  following settings to the dataset, labelset, bucket policy and backbone
  already approved for this experiment. For GastroNet provide an explicit
  checkpoint under `/inputs/checkpoints`. ImageNet downloads are disabled.

```yaml
base_dir: /inputs
training_root: /inputs
checkpoints_dir: /inputs/checkpoints
runs_dir: /outputs
create_dirs: false
data_source: postgres
device: cuda
frozen_registry: true
save_bucket_snapshot: false
reviewed_only: true
treat_unlabeled_as_negative: false
frame_materialization:
  enabled: false
loader_workers: 0
prefetch_factor: 2
log_interval: 100
bf16: false
```

### Observe and recover

The trainer emits JSON events on stderr with an opaque run ID. Follow
`training.started`, `training.resources`, `training.data`, `training.progress`, `training.epoch`,
`training.saved` and `training.completed`. Progress reports the running
epoch loss, samples per second and peak allocated GPU bytes. A null F1
means F1 was unavailable. Inspect the saved selection metric for the
distinction between validation loss and F1. The trainer calculates class
weights exclusively from the training split, so historical runs that used
all labels are not directly comparable.

Allow UID 10001 to write the encrypted output claim. Each run owns a private
directory under `/outputs`. Consume its model and metadata only after the
Job succeeds. A failure reports the phase and exception class. A killed
process may emit no final event. Inspect container exit status, resource
limits and the last progress event. Automatic retries are disabled. Keep
partial runs separate and resubmit from a verified snapshot under a new ID.
There is no mid-epoch resume or automatic model registration.

For one CPU keep workers at zero. With more CPUs reserve one for training.
Positive worker counts reuse spawned workers between epochs. Size shared
memory for prefetched batches and account for per-worker dataset copies.
Validation and test use one host buffer for logits and reuse targets and masks.
Host metadata and logits still grow with dataset size. Compare throughput,
peak memory and validation quality on the same approved sample before enabling
BF16. Only the training forward pass uses BF16. The masked focal loss stays
in FP32. Unsupported devices fail admission to BF16 training.

## Branches and PyPI Releases

LX-AI is distributed through PyPI under the package name
`lx-ai-module`.

The following releases represent different development stages
of the LX-AI framework.

## PyPI Releases

| Branch | Version | Description | PyPI |
|---|---|---|---|
| `prototype` | `0.1.4` | Original prototype implementation | [PyPI](https://pypi.org/project/lx-ai-module/0.1.4/) |
| `prototype` | `0.1.5` | Updated prototype with integrated refactor architecture | [PyPI](https://pypi.org/project/lx-ai-module/0.1.5/) |
| `refactor` | `0.2.0b1` | Refactored beta implementation | [PyPI](https://pypi.org/project/lx-ai-module/0.2.0b1/) |

### Prototype Release — v0.1.4

The previous prototype release provides the original LX-AI
training framework, including:

- PostgreSQL and SQLite database workflows.
- Legacy JSONL data integration.
- Multi-label image classification.
- GastroNet ResNet50 and standard model backbones.
- Focal loss and unknown-label masking.
- Persistent video bucket assignments.
- Deterministic dataset splitting.
- Model training, evaluation and metadata export.

PyPI:

https://pypi.org/project/lx-ai-module/0.1.4/

Installation:

```bash
python -m pip install "lx-ai-module==0.1.4"
```

### Refactor Release — v0.2.0b1

The refactor release introduces a modular architecture and
improved integration with Endoreg DB while retaining the
existing LX-AI training capabilities.

Major improvements include:

- Modular Endoreg DB integration.
- Django ORM-based database repositories.
- Repository factories and explicit integration contracts.
- Data transfer objects and database model mappers.
- Dependency injection for database and media operations.
- PostgreSQL development and production workflows.
- Optimized annotation retrieval.
- Deferred loading of large video timeline metadata.
- Temporal frame sampling.
- On-demand frame materialization.
- Canonical PTS-based frame extraction.
- Protected encrypted media access.
- Media export readiness and SHA-256 integrity verification.
- Environment-scoped development plaintext media support.
- Improved runtime storage configuration.

PyPI:

https://pypi.org/project/lx-ai-module/0.2.0b1/

Installation:

```bash
python -m pip install "lx-ai-module==0.2.0b1"
```

Alternatively, using UV:

```bash
uv pip install "lx-ai-module==0.2.0b1"
```

The version is explicitly specified because this is a beta
pre-release.

### Current Prototype Branch

The refactor implementation has been integrated into the
prototype branch through a fast-forward merge.

The updated prototype branch now includes the refactored
architecture, subsequent implementation improvements,
expanded regression tests and updated documentation.

The historical PyPI release `0.1.4` remains available for
compatibility with previous workflows.

The published refactor release `0.2.0b1` represents the
package at the time of its publication. Subsequent source
changes are not automatically included in that release.

### Verify Installed Version

```bash
python -c "from importlib.metadata import version; print(version('lx-ai-module'))"
```

### Verify Package Import

```bash
python -c "import lx_ai; print('lx_ai imported successfully')"
```


---



## Production Workflow and Preflight Guide

Before deploying or running LX-AI with a production PostgreSQL
database, review the complete production workflow and preflight guide.

**[LX-AI Production Workflow and Preflight Guide](./LX_AI_Development_and_Production_Guide.md)**

This guide provides a structured technical reference for developers,
ML engineers, platform engineers and production operators.

It covers:

- Runtime configuration and dependency compatibility.
- PostgreSQL connectivity and database schema requirements.
- Endoreg DB models, database relationships and dataset membership.
- LabelSet configuration and annotation compatibility.
- Processed video availability and media export readiness.
- Encrypted media access and SHA-256 integrity verification.
- Canonical PTS timelines and frame coordinate validation.
- Training YAML configuration and environment variables.
- Temporal sampling and on-demand frame materialization.
- Dataset construction and video-level leakage prevention.
- Model training, evaluation and artifact persistence.
- Integration contracts, DTOs and repository responsibilities.
- Known failure scenarios, diagnostic commands and troubleshooting.
- Production readiness checks and deployment review gates.

The document explains the complete PostgreSQL-to-model training
workflow, including prerequisites, execution stages, expected
outputs and validation requirements.

Complete the applicable preflight checks before launching
production training.

---


## Table of Contents

- [Core Capabilities](#core-capabilities)
- [Production Workflow and Preflight Guide](#production-workflow-and-preflight-guide)
- [New Refactor Implementation](#new-refactor-implementation)
- [Architecture](#architecture)
- [Design Principles](#design-principles)
- [Installation and Setup](#installation-and-setup)
- [Runtime Configuration](#runtime-configuration)
- [Database Configuration](#database-configuration)
- [Running the Training Pipeline](#running-the-training-pipeline)
- [Training Configuration](#training-configuration)
- [Data Sources](#data-sources)
- [Endoreg DB Integration](#endoreg-db-integration)
- [Temporal Frame Sampling](#temporal-frame-sampling)
- [Frame Materialization](#frame-materialization)
- [Media Security and Integrity](#media-security-and-integrity)
- [Unknown Label Handling](#unknown-label-handling)
- [Dataset and Bucket Splitting](#dataset-and-bucket-splitting)
- [Supported Backbones](#supported-backbones)
- [Training Flow](#training-flow)
- [Loss and Metrics](#loss-and-metrics)
- [Outputs](#outputs)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [License](#license)

---

## Core Capabilities

### Multi-label Classification

- Supports multiple simultaneous labels per image.
- Supports endoscopic labels such as polyp, blood and instrument.
- Supports incomplete annotations using label masking.
- Preserves frame-level multilabel relationships.
- Supports positive, negative and unknown label semantics.

### Flexible Data Sources

- PostgreSQL for development and production workflows.
- SQLite for isolated automated testing and compatible local workflows.
- JSONL for legacy annotation-based workflows.
- Optional CSV-based import workflows.
- Database access through a modular Django ORM integration layer.

### Robust Dataset Handling

- Dataset selection using database dataset identifiers.
- Label filtering by labelset identifier and version.
- Frame-level annotation aggregation.
- Multilabel target vector construction.
- Label-mask construction.
- Explicit handling of known positives, known negatives and unknown labels.
- Configurable open-world and closed-world label semantics.
- Materialized frame path resolution.
- Legacy frame path compatibility.

### Stable and Reproducible Data Splitting

- Deterministic bucket-based splitting.
- Video-level grouping.
- Persistent video bucket registry.
- Stable bucket assignment across repeated experiments.
- Train, validation and test split exclusivity.
- Split integrity and leakage checks.
- Optional bucket snapshots.

### Model Architecture Flexibility

- GastroNet ResNet50 for medical-domain classification.
- ImageNet-pretrained standard backbones.
- Randomly initialized backbone support.
- Configurable backbone freezing.
- Modular extension for additional architectures.

### Training Features

- Multi-label focal loss.
- Per-label class weighting.
- Masking of unknown labels.
- Separate learning rates for backbone and classification head.
- Optional backbone freezing.
- Cosine annealing scheduler with warmup.
- Configurable batch size and training epochs.
- Configurable device selection.
- Random seed configuration.
- Validation-based checkpoint selection.

### Evaluation and Metrics

- Precision.
- Recall.
- F1-score.
- Accuracy.
- True positives, false positives, true negatives and false negatives.
- Per-label metrics.
- Standard evaluation with negative examples.
- Positives-only evaluation when negatives are unavailable.

### Data Validation and Diagnostics

- Dataset validation reports.
- Label distribution analysis.
- Dataset imbalance detection.
- Video-level diagnostics.
- Dataset-level diagnostics.
- Temporal sampling diagnostics.
- Frame materialization diagnostics.
- Split integrity checks.
- Runtime path diagnostics.
- Database backend validation.

### Reproducibility and Traceability

- Training configuration captured in metadata.
- Saved model weights.
- Training history.
- Final evaluation metrics.
- Persistent bucket assignments.
- Deterministic dataset splitting.
- Optional bucket snapshots.
- Canonical frame-coordinate validation.
- Source media content-integrity verification.

---

## New Refactor Implementation

The refactor introduces a modular integration architecture while
retaining the existing training, evaluation and dataset functionality.

### Endoreg DB Integration

- Dedicated Endoreg DB integration package.
- Django ORM-based repository implementation.
- Repository factory for database backend selection.
- Database backend compatibility validation.
- Explicit repository and media adapter contracts.
- Dependency injection for database and media operations.
- Data transfer objects for exchanging annotation and frame metadata.
- Mapping between Django models and LX-AI data structures.
- Reduced direct coupling between training logic and database models.

### Database Performance Optimization

- Optimized annotation retrieval using Django ORM relationships.
- Related frame, video and label information retrieved through
  controlled query construction.
- Deferred retrieval of large video metadata during annotation loading.
- Chunked annotation iteration.
- Reduced redundant transfer of canonical timeline metadata.
- Preservation of required annotation and frame information.

### Temporal Frame Sampling

- Configurable temporal sampling before frame extraction.
- Sequence-based annotation grouping.
- Minimum temporal frame-distance configuration.
- Maximum sampled frames per sequence.
- Sequence-gap detection.
- Optional sequence splitting when labels change.
- Rare-label-aware sampling.
- Preservation of multilabel frame relationships.
- Correct handling of zero-based frame numbering.
- Per-video and label-distribution diagnostics.

### On-demand Frame Materialization

- Extract required training frames from processed videos.
- Avoid extracting every frame when only a subset is needed.
- Reuse existing materialized frames where permitted.
- Associate multiple annotations with the same extracted frame.
- Preserve frame identity and annotation metadata.
- Explicitly reject missing required materialized paths.
- Prioritize resolved materialized paths during dataset construction.
- Retain compatibility with legacy frame paths.

### Canonical Video Timeline Integration

- Native presentation timestamp-based frame extraction.
- Integration with Endoreg DB canonical timeline evidence.
- Validation of frame ordinals and presentation timestamps.
- Verification of source time-base information.
- Support for variable frame timing.
- Avoidance of fixed-FPS assumptions when native timestamps are required.
- Explicit failure when mandatory timeline evidence is missing or invalid.

### Secure Media Access

- Integration with Endoreg DB media export readiness checks.
- Validation of processed media availability.
- Anonymization readiness verification.
- SHA-256 content-integrity verification.
- Protected access to encrypted processed media.
- Existing encryption master-key requirements preserved.
- Environment-scoped plaintext media support for development.
- Temporary, object-scoped filesystem storage access for validated
  development plaintext media.
- Restoration of the original storage backend after media access.

### Runtime Storage Integration

- Canonical Endoreg DB runtime directory topology.
- Runtime directory initialization through Endoreg DB APIs.
- Runtime storage contract validation.
- Separation of application data, processed media and training artifacts.
- Explicit runtime configuration for development, production and testing.

### Testing Infrastructure

- Dedicated isolated Django test settings.
- In-memory SQLite test database configuration.
- Independent temporary test runtime directories.
- Canonical Endoreg DB test storage initialization.
- Automatic cleanup of process-owned temporary runtime directories.
- Colour-coded regression test reporting.
- Test contract descriptions.
- Setup, execution and teardown diagnostics.
- Collection-error reporting.
- Expected-failure and unexpected-pass reporting.
- Sequential and parallel test execution.
- Repository, mapper and media integration contract tests.

---

## Architecture

```mermaid
flowchart TD
    A[Training configuration] --> B[Runtime initialization]
    B --> C[Database repository factory]
    C --> D[Django ORM repository]
    D --> E[Endoreg DB]
    E --> F[Annotation and frame DTOs]
    F --> G[Temporal frame sampling]
    G --> H[Frame materialization adapter]
    H --> I[Media readiness and integrity validation]
    I --> J[Canonical PTS frame extraction]
    J --> K[Resolved training frame paths]
    K --> L[Dataset construction]
    L --> M[Label vectors and masks]
    M --> N[Dataset validation]
    N --> O[Persistent video bucket assignment]
    O --> P[Train validation and test splits]
    P --> Q[PyTorch datasets and loaders]
    Q --> R[Model training]
    R --> S[Validation and checkpoint selection]
    S --> T[Test evaluation]
    T --> U[Model weights metadata and reports]
```

### Architectural Responsibilities

| Component | Responsibility |
|---|---|
| Configuration | Training and runtime configuration |
| Repository factory | Database backend selection |
| Django ORM repository | Annotation and labelset retrieval |
| DTOs and mappers | Database-to-training data conversion |
| Temporal sampler | Selection of representative annotated frames |
| Media adapter | Frame materialization interface |
| Media bridge | Protected Endoreg DB media access |
| Dataset builder | Image paths, targets and label masks |
| Bucket registry | Persistent video bucket assignments |
| Split validation | Split exclusivity and leakage prevention |
| Trainer | Model optimization and evaluation |
| Reporting | Training metadata and diagnostics |

---

## Design Principles

### No Data Leakage

Frames belonging to the same video must remain within the same split.

Video-level grouping and split integrity validation prevent
same-video leakage between training, validation and test datasets.

Additional patient-level or examination-level grouping must be
validated separately when required by the study design.

### Reproducibility First

Persistent bucket assignments, configuration metadata and controlled
random seeds support reproducible experiments.

Reproducibility also depends on the source dataset, registry state,
software versions and execution environment.

### Explicit Label Semantics

Unknown labels are not silently treated as negatives unless
explicitly configured.

### Separation of Concerns

Database access, media access, sampling, dataset construction,
splitting, training and evaluation are independently testable.

### Data Integrity First

Training media must correspond to the expected source artifact
and canonical frame coordinates.

Invalid media, missing timeline evidence and incomplete frame
materialization must not silently produce training data.

### Security by Environment

Development, production and testing use separate configuration.

Development-only plaintext access must not weaken production
encryption requirements.

### Production-Aware Design

The architecture supports both local development and service-based
execution while preserving the applicable database and media
security contracts.

---

## Installation and Setup

### Package Installation

```bash
uv pip install "lx-ai-module==0.2.0b1"
```

### Verify Installation

```bash
python -c "import lx_ai; print('lx_ai imported successfully')"
```

Verify the installed package version:

```bash
python -c "from importlib.metadata import version; print(version('lx-ai-module'))"
```

### Source-based Development

Clone the repository and work from `prototype` (see
[BRANCHING.md](BRANCHING.md)):

```bash
git clone --branch prototype https://github.com/wg-lux/lx-ai.git

cd lx-ai
```

Enter the development environment:

```bash
devenv shell
```

Install the locked dependencies:

```bash
uv sync --locked --all-extras --dev
```

### Dependencies on Other lx Packages

`endoreg-db` and `lx-dtypes` are installed as published wheels from PyPI at
the versions pinned in `pyproject.toml` and `uv.lock`. There are no
submodules. To work against an unreleased `endoreg-db`, install your local
checkout into the environment temporarily (`uv pip install -e ../endoreg-db`)
and do not commit a changed `uv.lock` that points to it.

Upgrading `endoreg-db` usually means upgrading `torch`, `torchvision` and
`lx-dtypes` together, because `endoreg-db` pins them. Run the full test
suite after `uv lock --upgrade-package endoreg-db`.

### Prepare Runtime Assets

```bash
python -m lx_ai.scripts.prepare_runtime_assets
```

Ensure that the required pretrained model checkpoints and runtime
configuration are available before starting training.

---

## Runtime Configuration

### Configuration Files

The primary environment configuration is maintained through:

- `.env`
- `secretspec.toml`
- `devenv.nix`
- Service-generated `.env.systemd`
- Django settings modules
- Training YAML configuration

Use fully resolved absolute paths in environment files when
variable interpolation is not supported.

### Runtime Variables

| Variable | Purpose |
|---|---|
| `HOME_DIR` | User-specific home directory |
| `WORKING_DIR` | LX-AI repository root |
| `DATA_DIR` | Main LX-AI runtime data root |
| `CONF_DIR` | Configuration directory |
| `STORAGE_DIR` | Configured storage location |
| `FRAME_DIR` | Frame directory |
| `LX_RUNTIME_ROOT` | Canonical Endoreg DB runtime root |
| `TRAINING_ROOT` | Training artifact root |
| `CHECKPOINTS_DIR` | Model checkpoint directory |
| `RUNS_DIR` | Training runs and output artifacts |
| `BUCKET_SNAPSHOT_DIR` | Bucket assignment snapshots |
| `BACKBONE_CHECKPOINT` | Pretrained backbone checkpoint |
| `TRAINING_CONFIG_PATH` | Training YAML configuration |
| `FRAME_MATERIALIZATION_OUTPUT_ROOT` | Generated training frames |
| `CSV_DIR` | Optional CSV import directory |
| `SQLITE_DB_PATH` | Compatible SQLite database location |
| `LEGACY_IMAGE_DIR` | Legacy JSONL image directory |
| `LEGACY_JSONL_PATH` | Legacy JSONL annotations |
| `FRAME_PATH_REMAP_SOURCE` | Original frame path prefix |
| `FRAME_PATH_REMAP_TARGET` | Remapped frame path prefix |

### Example Environment Configuration

Configure the following variables using the actual deployment
or development environment values:

```dotenv
HOME_DIR=<absolute-home-directory>
WORKING_DIR=<absolute-repository-directory>

DATA_DIR=<absolute-runtime-data-directory>
CONF_DIR=<absolute-configuration-directory>
STORAGE_DIR=<absolute-storage-directory>
FRAME_DIR=<absolute-frame-directory>

LX_RUNTIME_ROOT=<absolute-endoreg-runtime-root>

TRAINING_ROOT=<absolute-training-directory>
CHECKPOINTS_DIR=<absolute-checkpoint-directory>
RUNS_DIR=<absolute-runs-directory>
BUCKET_SNAPSHOT_DIR=<absolute-bucket-snapshot-directory>

BACKBONE_CHECKPOINT=<absolute-model-checkpoint-file>

TRAINING_CONFIG_PATH=lx_ai/ai_model_config/train_sandbox_postgres.yaml

FRAME_MATERIALIZATION_OUTPUT_ROOT=<absolute-generated-frame-directory>

CSV_DIR=<absolute-csv-import-directory>
SQLITE_DB_PATH=<absolute-sqlite-database-file>
```

Optional legacy variables:

```dotenv
LEGACY_IMAGE_DIR=<absolute-legacy-image-directory>
LEGACY_JSONL_PATH=<absolute-jsonl-file>

FRAME_PATH_REMAP_SOURCE=<original-frame-prefix>
FRAME_PATH_REMAP_TARGET=<local-frame-prefix>
```

### Configuration Ownership

| Configuration | Used by |
|---|---|
| Runtime directories | Django settings and Endoreg DB |
| Training paths | Training YAML and training orchestration |
| Backbone checkpoint | Model initialization |
| Bucket snapshots | `lx_ai/training/bucket_snapshot.py` |
| Training configuration | `lx_ai/run_training.py` |
| JSONL configuration | `data_loader_for_model_input.py` |
| CSV configuration | `scripts/import_csv_sqlite.py` |
| Frame path remapping | `data_loader_for_model_training.py` |
| Materialization output | Media adapter and frame materializer |

---

## Database Configuration

### Environment Separation

| Environment | Settings module | Database |
|---|---|---|
| Development | `lx_ai.settings.settings_dev` | PostgreSQL |
| Production | `lx_ai.settings.settings_prod` | PostgreSQL |
| Testing | `lx_ai.settings.settings_test` | SQLite in-memory |

The current refactor development settings use PostgreSQL.

SQLite remains available through compatible repository
configurations and the dedicated automated test environment.

Changing `DB_BACKEND` alone does not change Django's configured
database engine.

### Development PostgreSQL

Export the following variables before starting LX-AI:

```bash
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev

export DB_BACKEND=postgresql

export DJANGO_DB_ENGINE=django.db.backends.postgresql
export DEV_DB_ENGINE=django.db.backends.postgresql

export DEV_DB_NAME="<database_name>"
export DEV_DB_USER="<database_user>"
export DEV_DB_HOST="localhost"
export DEV_DB_PORT="5432"

export DEV_DB_PASSWORD_FILE="<existing_database_password_file>"

export DJANGO_DB_PASSWORD_FILE="$DEV_DB_PASSWORD_FILE"

export DEV_DB_PASSWORD="$(cat "$DEV_DB_PASSWORD_FILE")"
```

Replace the placeholder values with the existing environment
configuration.

The current development settings require `DEV_DB_PASSWORD`
to be available when Django initializes.

Do not commit passwords or secret files into the repository.

Verify PostgreSQL availability:

```bash
pg_isready -h "$DEV_DB_HOST" -p "$DEV_DB_PORT"
```

Verify Django configuration:

```bash
python manage.py check
```

### Production PostgreSQL

Production environment variables are normally provided through
the service configuration and generated `.env.systemd`.

```bash
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_prod

export DB_BACKEND=postgresql

export DJANGO_DB_ENGINE=django.db.backends.postgresql

export DJANGO_DB_HOST="<database_host>"
export DJANGO_DB_PORT="5432"

export DJANGO_DB_NAME="<database_name>"
export DJANGO_DB_USER="<database_user>"

export DJANGO_DB_PASSWORD_FILE="<existing_service_password_file>"

export DJANGO_DB_SSLMODE=prefer
```

Production configuration must preserve:

- Existing service credentials.
- Existing database access controls.
- Existing encryption master-key configuration.
- Existing media storage topology.
- Production media export readiness requirements.
- Production security restrictions.

The development plaintext media exception must remain disabled
in production.

### Isolated Testing Database

The automated test environment uses:

```bash
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_test
export DB_BACKEND=sqlite
```

The test settings configure:

```python
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
        "CONN_MAX_AGE": 0,
    }
}
```

The test suite must not depend on development or production
database credentials.

Tests requiring real ORM operations must explicitly initialize
their test schema and fixtures.

PostgreSQL-specific integration tests require a separate,
disposable PostgreSQL test database.

---

## Running the Training Pipeline

### Development Workflow

Enter the repository development environment:

```bash
devenv shell
```

Configure the runtime environment and export the development
PostgreSQL variables documented above.

Select the training configuration:

```bash
export TRAINING_CONFIG_PATH=lx_ai/ai_model_config/train_sandbox_postgres.yaml
```

Validate database connectivity:

```bash
pg_isready -h "$DEV_DB_HOST" -p "$DEV_DB_PORT"
```

Validate Django:

```bash
python manage.py check
```

Start training:

```bash
python lx_ai/run_training.py
```

Alternatively:

```bash
python -m lx_ai.run_training
```

### Training with Persistent Logs

```bash
set -o pipefail

python -u lx_ai/run_training.py 2>&1 | tee training_postgres.log
```

The `-u` option enables unbuffered Python output so that
training diagnostics are visible during execution.

### Runtime Storage Initialization

When preparing a new development runtime, initialize the
canonical Endoreg DB directory structure.

Ensure `LX_RUNTIME_ROOT` points to the intended development
runtime before executing:

```bash
python - <<'PY'
import os
from pathlib import Path

from endoreg_db.utils.paths import EndoregPathsModel

root = Path(os.environ["LX_RUNTIME_ROOT"]).resolve()

paths = EndoregPathsModel.from_root(root)
paths.ensure_directories()

print("Canonical runtime initialized:", root)
PY
```

Do not use a production runtime root for development
initialization.

---

## Training Configuration

The primary training configuration file is:

```text
lx_ai/ai_model_config/train_sandbox_postgres.yaml
```

It controls:

- Dataset selection.
- Labelset selection and version.
- Data source.
- Runtime and output paths.
- Model backbone and checkpoint.
- Training hyperparameters.
- Backbone freezing.
- Loss configuration.
- Scheduler configuration.
- Device selection.
- Unknown-label behavior.
- Temporal frame sampling.
- Frame materialization.
- Bucket assignment and split generation.

### Example Configuration

```yaml
dataset_uuid: sandbox_ds

data_source: postgres

dataset_ids: [2]

labelset_id: 2
labelset_version_to_train: 2

treat_unlabeled_as_negative: false

base_dir: "$DATA_DIR"
training_root: "$TRAINING_ROOT"
checkpoints_dir: "$CHECKPOINTS_DIR"
runs_dir: "$RUNS_DIR"

backbone_name: gastro_rn50
backbone_checkpoint: "$BACKBONE_CHECKPOINT"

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
  output_root: "$FRAME_MATERIALIZATION_OUTPUT_ROOT"
  fps: 50.0
  ext: jpg
  overwrite: false
```

This is a development smoke-run configuration.

Dataset identifiers, labelset identifiers, model parameters and
training epochs must be selected for the actual experiment.

### Dataset Selection

```yaml
dataset_ids: [1, 2, 3]
```

The dataset identifiers select the actual database datasets.

`dataset_uuid` is a logical identifier used for experiment
naming and output artifacts. It does not replace `dataset_ids`.

### Labelset Selection

```yaml
labelset_id: 2
labelset_version_to_train: 2
```

The selected labelset and version must exist in the database.

Only labels belonging to the selected training labelset are
included in the resulting training targets.

### Training Hyperparameters

| Parameter | Purpose |
|---|---|
| `num_epochs` | Number of training epochs |
| `batch_size` | Samples per training batch |
| `lr_head` | Classification-head learning rate |
| `lr_backbone` | Backbone learning rate |
| `freeze_backbone` | Disable backbone parameter training |
| `gamma_focal` | Focal loss focusing parameter |
| `alpha_focal` | Focal loss balancing parameter |
| `use_scheduler` | Enable learning-rate scheduling |
| `warmup_epochs` | Learning-rate warmup duration |
| `min_lr` | Minimum scheduled learning rate |
| `device` | Training device selection |
| `random_seed` | Experiment random seed |

---

## Data Sources

### PostgreSQL Mode

Use:

```yaml
data_source: postgres
```

PostgreSQL is the configured database for the current
development and production workflows.

The repository factory validates compatibility between
the requested backend and the configured Django connection.

### SQLite Mode

SQLite is supported by compatible database repository
configurations and the isolated test environment.

The configured Django database engine and `DB_BACKEND`
must agree.

The current PostgreSQL development settings must not be
used as SQLite settings without explicit configuration.

### JSONL Mode

Legacy JSONL workflows use:

```yaml
data_source: jsonl
jsonl_path: <jsonl-annotation-file>
```

Expected legacy annotation structure:

```json
{
  "labels": ["polyp"],
  "old_examination_id": 1,
  "old_id": 10,
  "filename": "10.jpg"
}
```

Legacy JSONL inputs must satisfy the current dataset builder's
required metadata and path-resolution contracts.

### Optional CSV Import

The legacy CSV import utility is located at:

```text
lx_ai/scripts/import_csv_sqlite.py
```

Configure `CSV_DIR` and the applicable SQLite configuration
before using this workflow.

---

## Endoreg DB Integration

The integration layer is located under:

```text
lx_ai/integrations/endoreg_db/
```

### Database Repository

```text
lx_ai/integrations/endoreg_db/database/
```

The repository is responsible for:

- Dataset annotation retrieval.
- Labelset retrieval.
- Related frame and video metadata.
- Backend compatibility validation.
- Ordered and chunked query execution.
- Mapping ORM records into training-compatible data structures.

The Django ORM repository implementation is located at:

```text
lx_ai/integrations/endoreg_db/database/django_repository.py
```

Large video metadata is deferred during annotation retrieval
when it is not required by the annotation mapper.

This avoids repeatedly transferring large canonical timeline
metadata for annotations associated with the same video.

### Integration Contracts

```text
lx_ai/integrations/endoreg_db/contracts.py
```

Integration contracts define the boundaries between LX-AI
training logic and external database or media implementations.

They support controlled dependency injection and independent
unit testing.

### Compatibility Utilities

Existing loader utilities remain available under:

```text
lx_ai/utils/db_loader_for_model_input.py
lx_ai/utils/data_loader_for_model_input.py
lx_ai/utils/data_loader_for_model_training.py
```

These provide the applicable data-loading and dataset-building
entry points while the integration layer handles external
database and media access.

---

## Temporal Frame Sampling

Temporal sampling reduces redundant annotated frames before
media extraction and dataset construction.

The implementation is located at:

```text
lx_ai/utils/temporal_frame_sampler.py
```

### Configuration

```yaml
temporal_sampling:
  enabled: true
  max_frames_per_sequence: 10
  min_distance_frames: 50
  sequence_gap_frames: 250
  split_on_label_change: true
  rare_label_aware: true
```

### Sampling Parameters

| Parameter | Purpose |
|---|---|
| `enabled` | Enable temporal sampling |
| `max_frames_per_sequence` | Maximum selected frames per sequence |
| `min_distance_frames` | Configured minimum frame separation |
| `sequence_gap_frames` | Gap used to identify separate sequences |
| `split_on_label_change` | Separate sequences when labels change |
| `rare_label_aware` | Consider rare labels during selection |

Sampling operates on annotated frame groups and preserves
the associated multilabel annotations.

Zero is a valid frame number and must not be interpreted
as missing frame metadata.

The sampler reports annotation counts, frame counts,
sequence counts and label distributions.

Temporal sampling reduces redundancy but does not guarantee
a balanced dataset or sufficient samples for every label.

---

## Frame Materialization

Frame materialization generates the image files required
by the training dataset.

The orchestration utility is located at:

```text
lx_ai/utils/frame_materializer.py
```

The Endoreg DB media integration is located under:

```text
lx_ai/integrations/endoreg_db/media/
```

The protected media bridge is implemented in:

```text
lx_ai/integrations/endoreg_db/media/legacy_bridge.py
```

### Configuration

```yaml
frame_materialization:
  enabled: true
  output_root: "$FRAME_MATERIALIZATION_OUTPUT_ROOT"
  fps: 50.0
  ext: jpg
  overwrite: false
```

### Materialization Workflow

1. Receive selected annotation identifiers.
2. Resolve associated frame and video records.
3. Group requested frames by source video.
4. Validate processed media readiness.
5. Verify source media content integrity.
6. Resolve the canonical video timeline.
7. Extract the requested frames.
8. Associate extracted paths with annotation identifiers.
9. Verify that required materialized paths are available.
10. Add resolved frame paths to the training annotations.

### Generated Frame Layout

Generated frames use the configured materialization root
and video-specific directories.

```text
<materialization-output-root>/
└── video_<video_id>/
    ├── frame_<frame_id>.jpg
    └── frame_<frame_id>.jpg
```

Frame identifiers refer to the associated database frame
records.

Multiple annotations associated with the same frame can
reuse the same materialized image.

### Native Timestamp Extraction

The canonical video timeline is authoritative for
timestamp-based extraction.

The configured FPS value must not override canonical native
presentation timestamps when native extraction is required.

### Resolved Frame Path Priority

Materialized frame paths are communicated through:

```text
resolved_frame_path
```

The dataset builder should prioritize valid materialized
paths over stale legacy database frame paths.

Legacy path resolution remains available when no
materialized path is provided and the legacy path satisfies
the dataset requirements.

---

## Media Security and Integrity

### Processed Media Readiness

Media access is integrated with Endoreg DB's export
readiness policy.

The applicable validation includes:

- Processed media availability.
- Anonymization readiness.
- Required media state information.
- Canonical source hash.
- Applicable integrity evidence.
- Deployment-specific media export restrictions.

### Encrypted Media

Encrypted artifacts must be accessed through the existing
protected media workflow.

The configured encryption master key is required when
accessing encrypted content.

LX-AI must not silently bypass encryption requirements.

Existing vault credentials and master-key configuration
must remain under the control of the deployment environment.

### Development Plaintext Media

The development settings provide a controlled plaintext
media exception:

```python
LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA = True
```

The exception is restricted to the applicable development
conditions, including:

- Explicitly enabled development plaintext policy.
- Django debug mode.
- Development settings module.
- Standalone deployment role.
- Approved processed-media directory.
- Supported plaintext MP4 media.
- Media export readiness.
- Matching SHA-256 source content hash.

For qualifying plaintext media, a scoped filesystem storage
backend is used during canonical source verification and
frame extraction.

The original storage backend is restored after the scoped
operation.

Encrypted media continues to require the protected workflow
and applicable master-key configuration.

### Production Media Policy

Production must keep the development exception disabled:

```python
LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA = False
```

Production encryption, anonymization and media export
requirements remain applicable.

### Content Integrity

SHA-256 verification ensures that the selected processed
media corresponds to the expected source artifact.

Hash mismatches must be treated as integrity failures.

### Canonical Frame Coordinates

Native frame extraction depends on valid canonical timeline
evidence, including:

- Source artifact identity.
- Frame ordinal.
- Presentation timestamp.
- Time base.
- Timestamp mapping.

Missing or inconsistent evidence must be investigated
rather than replaced with arbitrary fixed-FPS calculations.

---

## Unknown Label Handling

Two modes are supported.

### Open-world Semantics

```yaml
treat_unlabeled_as_negative: false
```

- Known positives are included.
- Known negatives are included.
- Unknown labels are masked.
- Loss and metrics ignore masked labels.

### Closed-world Semantics

```yaml
treat_unlabeled_as_negative: true
```

- Unlabeled classes are treated as negatives.
- Use only when the annotation protocol supports this
  interpretation.

Missing annotations must not automatically be interpreted
as negative clinical findings.

---

## Dataset and Bucket Splitting

The dataset builder produces:

- Resolved image paths.
- Frame identifiers.
- Video identifiers.
- Multilabel target vectors.
- Label masks.
- Applicable dataset metadata.

### Bucket Configuration

```yaml
bucket_policy:
  num_buckets: 5
  validation_buckets: [3]
  test_buckets: [4]
```

All remaining buckets are assigned to training.

### Persistent Video Bucket Registry

The persistent registry supports:

- Stable video-to-bucket assignment.
- Repeated experiment consistency.
- Same-video grouping.
- Split exclusivity.
- Dataset integrity validation.

### Bucket Snapshots

```yaml
save_bucket_snapshot: true
```

Bucket snapshots preserve assignment information for
experiment traceability.

### Minimum Dataset Requirements

The selected dataset must contain sufficient independent
video groups to construct the required splits.

A single video cannot produce three non-empty,
video-disjoint training, validation and test splits.

Do not bypass split integrity validation merely to make
a small development fixture complete a training run.

---

## Supported Backbones

| Backbone | Description |
|---|---|
| `gastro_rn50` | GastroNet ResNet50 |
| `resnet50_imagenet` | ImageNet-pretrained ResNet50 |
| `resnet50_random` | Randomly initialized ResNet50 |
| `efficientnet_b0_imagenet` | ImageNet-pretrained EfficientNet-B0 |

Backbones are implemented in:

```text
lx_ai/ai_model/model_backbones.py
```

Example:

```yaml
backbone_name: gastro_rn50
backbone_checkpoint: "$BACKBONE_CHECKPOINT"
freeze_backbone: true
```

The configured checkpoint must be compatible with the
selected architecture.

---

## Training Flow

The main entry point is:

```text
lx_ai/run_training.py
```

Training is managed by:

```text
lx_ai/ai_model_training/trainer_gastronet_multilabel.py
```

The complete workflow consists of:

1. Initialize the runtime environment.
2. Initialize Django and Endoreg DB.
3. Load and validate `TrainingConfig`.
4. Resolve the configured data source.
5. Retrieve dataset annotations.
6. Retrieve the selected labelset.
7. Apply temporal frame sampling.
8. Materialize required training frames.
9. Validate source media and canonical coordinates.
10. Construct the training dataset.
11. Build multilabel vectors and masks.
12. Generate dataset distribution diagnostics.
13. Resolve persistent video bucket assignments.
14. Generate train, validation and test splits.
15. Validate split integrity.
16. Create PyTorch datasets and data loaders.
17. Initialize the selected backbone and classification head.
18. Configure loss, optimizer and scheduler.
19. Train for the configured epochs.
20. Validate model performance.
21. Select the best checkpoint.
22. Evaluate the test split.
23. Save model weights and metadata.
24. Generate training and evaluation reports.

---

## Loss and Metrics

### Loss

Implementation:

```text
lx_ai/ai_model/losses.py
```

Core functions:

- `focal_loss_with_mask`
- `compute_class_weights`

Supported functionality:

- Multi-label logits.
- Per-label class weighting.
- Unknown-label masking.
- Focal alpha configuration.
- Focal gamma configuration.

### Metrics

Implementation:

```text
lx_ai/ai_model_matrics/metrics.py
```

Supported metrics:

- Precision.
- Recall.
- F1-score.
- Accuracy.
- True positives.
- False positives.
- True negatives.
- False negatives.
- Per-label metrics.
- Positives-only evaluation.

Metrics must be interpreted according to the available
positive and negative annotation evidence.

---

## Outputs

Training artifacts are saved under the configured
`RUNS_DIR`.

### Model Weights

```text
dataset_<dataset_uuid>_<backbone_name>_v<labelset_version>_multilabel.pth
```

### Model Metadata

```text
dataset_<dataset_uuid>_<backbone_name>_v<labelset_version>_multilabel_meta.json
```

Metadata includes applicable information such as:

- Training configuration.
- Selected labelset.
- Used labels.
- Training history.
- Final test metrics.
- Bucket policy.
- Dataset and split sizes.

### Additional Artifacts

Depending on configuration and execution:

- Materialized training frames.
- Dataset validation reports.
- Label distribution diagnostics.
- Bucket snapshots.
- Model checkpoints.
- Training logs.
- Evaluation reports.

Runtime artifacts must not be committed to Git or included
in public package distributions unless explicitly intended.

---

## Testing

The refactor includes isolated test configuration and
colour-coded regression reporting.

### Test Configuration

```text
lx_ai/settings/settings_test.py
tests/conftest.py
```

The test infrastructure selects the dedicated test settings
before collecting application test modules.

It configures an isolated SQLite database and temporary
runtime storage.

Development and production PostgreSQL credentials are not
required for ordinary unit tests.

### Run All Tests Sequentially

Recommended during development and debugging:

```bash
set -o pipefail

python -m pytest tests/ \
    -o addopts="" \
    -vv \
    -s \
    --color=yes \
    --tb=long \
    -ra \
    2>&1 | tee test_refactor_sequential.log
```

This command disables the configured default pytest options,
including parallel execution and coverage options.

### Run the Complete Configured Regression Suite

```bash
set -o pipefail

python -m pytest tests/ \
    -vv \
    --color=yes \
    --tb=long \
    -ra \
    2>&1 | tee test_refactor_full.log
```

This command uses the pytest configuration defined in
`pyproject.toml`.

### Run Tests with HTML Coverage

```bash
python -m pytest tests/ \
    --cov=lx_ai \
    --cov-report=term-missing \
    --cov-report=html \
    --color=yes
```

Open the coverage report:

```bash
firefox htmlcov/index.html
```

### Run a Single Test File

```bash
python -m pytest \
    tests/ai_model_config/test_training_config.py \
    -o addopts="" \
    -vv \
    --color=yes
```

### Run Repository Integration Tests

```bash
python -m pytest \
    tests/integrations/endoreg_db/ \
    -o addopts="" \
    -vv \
    --color=yes \
    --tb=long
```

### Run Media Materialization Tests

```bash
python -m pytest \
    tests/utils/test_frame_materializer_bridge.py \
    tests/utils/test_endoregdb_encrypted_frame_bridge.py \
    tests/utils/test_materialized_frame_path_priority_contract.py \
    -o addopts="" \
    -vv \
    -s \
    --color=yes \
    --tb=long
```

### Verify Test Collection

```bash
python -m pytest tests/ \
    -o addopts="" \
    --collect-only \
    -vv \
    --color=yes
```

### Rerun Failed Tests

```bash
python -m pytest tests/ \
    -o addopts="" \
    --lf \
    -vv \
    --color=yes \
    --tb=long
```

### Test Coverage Areas

The test suite covers contracts relating to:

- Training configuration.
- Dataset specifications.
- Dataset construction.
- Label processing.
- Unknown-label masking.
- Loss functions.
- Evaluation metrics.
- Bucket hashing.
- Bucket allocation.
- Persistent bucket registry.
- Split integrity.
- Split sanity checks.
- Distribution reporting.
- Database loaders.
- Repository factory.
- ORM repository query construction.
- Integration data mappers.
- Temporal frame sampling.
- Zero-based frame numbering.
- Frame materialization.
- Materialized path priority.
- Generated frame layout.
- Encrypted media bridge behavior.
- Runtime storage paths.
- Production media-root configuration.
- Training pipeline smoke execution.

### Colour-coded Regression Reporting

| Status | Meaning |
|---|---|
| PASS | Assertions and teardown completed successfully |
| FAIL | Setup, execution or teardown failure |
| SKIP | Test skipped |
| XFAIL | Expected failure |
| XPASS | Unexpected pass |
| INCOMPLETE | Test did not complete normally |
| COLLECTION ERROR | Test module could not be collected |

The custom reporter provides:

- Test identifier.
- Test contract description.
- Execution duration.
- Failure phase.
- Failure diagnostics.
- Skip and expected-failure reasons.
- Consolidated regression summary.
- Pytest exit status.

### Temporary Test Runtime

Endoreg DB requires its canonical runtime directory
structure during Django application initialization.

The test settings therefore create a temporary runtime
owned by the current test process.

The temporary runtime is necessary to:

- Isolate test-generated files.
- Satisfy Endoreg DB runtime validation.
- Avoid using existing development storage.
- Avoid using production storage.
- Support controlled filesystem-related tests.

Yellow diagnostic messages explain why the temporary
runtime is created and that it will be deleted after
execution.

Example:

```text
[TEMPORARY TEST RUNTIME] Creating isolated runtime storage.

[TEMPORARY TEST RUNTIME] Endoreg DB requires its canonical
storage topology during Django initialization.

[TEMPORARY TEST RUNTIME] This directory will be automatically
deleted when the test process exits.
```

During normal process shutdown, the test runtime cleanup
removes only the directory owned by that test process.

Successful cleanup is reported in green:

```text
[CLEANUP PASSED] Temporary test directories deleted successfully.
```

Cleanup failures are reported in red.

Existing development directories, production directories,
vault files, database credentials and encryption master
keys are not cleanup targets.

Temporary directories from previous executions are not
automatically deleted by this cleanup mechanism.

Forced process termination or a system crash may prevent
normal cleanup.

Individual tests that create additional temporary files
should use their own controlled cleanup mechanism.

### Verification Scope

Unit tests and mocked integration tests verify individual
application contracts.

They do not replace full integration verification involving:

- Real PostgreSQL database operations.
- Real encrypted media access.
- Native PTS extraction from actual processed videos.
- Complete model training.
- Production service execution.

Production readiness requires these workflows to be
validated independently.

---

## Troubleshooting

### Missing Development Database Password

Example error:

```text
KeyError: DEV_DB_PASSWORD
```

Verify the development environment variables:

```bash
export DEV_DB_PASSWORD_FILE="<existing_password_file>"

export DEV_DB_PASSWORD="$(cat "$DEV_DB_PASSWORD_FILE")"
```

Do not print or commit the resolved password.

For automated tests, use the isolated test settings instead
of exporting development database credentials.

### Database Backend Mismatch

Ensure the requested backend agrees with the configured
Django database engine.

```bash
export DB_BACKEND=postgresql

export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev
```

### PostgreSQL Connection Failure

```bash
pg_isready -h "$DEV_DB_HOST" -p "$DEV_DB_PORT"
```

Verify database name, user, host, port and password-file
configuration.

### Missing Runtime Directory

Example:

```text
Runtime path does not exist or is not a directory
```

Initialize the complete canonical Endoreg DB runtime
topology using its directory initialization API.

Do not bypass runtime storage validation.

### Missing Labelset

Verify that:

- `labelset_id` exists.
- `labelset_version_to_train` exists.
- The selected version contains the intended training labels.

### Empty Dataset

Verify that:

- The configured dataset identifiers exist.
- Annotations are associated with the selected datasets.
- The selected labelset contains relevant annotation labels.
- Sampling retains suitable annotated frames.
- Required media is available.

### Missing Image File

When using materialization, verify:

- Materialization is enabled.
- The processed source video exists.
- Media readiness validation succeeds.
- Required frames were extracted.
- Resolved materialized paths are available.

For compatible legacy path-remapping workflows:

```bash
export FRAME_PATH_REMAP_SOURCE="<original_frame_prefix>"

export FRAME_PATH_REMAP_TARGET="<local_frame_prefix>"
```

### Missing GastroNet Checkpoint

Verify:

```bash
test -f "$BACKBONE_CHECKPOINT"
```

Ensure the checkpoint is compatible with the configured
backbone.

### Missing Encryption Master Key

Example:

```text
A configured master key is required for encrypted storage
```

Encrypted media requires the existing authorized
master-key configuration.

For development plaintext media, verify that the
development-only policy conditions are satisfied.

Do not generate replacement master keys or weaken
production encryption requirements to bypass this error.

### Content Hash Mismatch

Verify that the processed source artifact matches the
canonical source hash recorded in the database.

Do not overwrite integrity evidence simply to make
frame extraction succeed.

### Missing Canonical Timeline Evidence

Example:

```text
Video has no pts_v1 timeline evidence
```

Verify that the processed video has valid canonical
timeline evidence and frame-coordinate metadata.

Use the applicable Endoreg DB timeline preparation or
reconciliation workflow.

Do not substitute arbitrary timestamps or fixed-FPS
coordinates for missing canonical evidence.

### Empty Training, Validation or Test Split

Verify that the dataset contains sufficient independent
video groups.

Review the bucket policy and persistent bucket assignments.

Do not move frames from the same video into multiple splits
to bypass the integrity checks.

### Missing Test Database Table

Example:

```text
no such table: endoreg_db_imageclassificationannotation
```

Determine whether the failing test is intended to be:

- An isolated unit test using a mocked repository or adapter.
- A database integration test requiring schema initialization.

Unit tests should inject or mock the correct integration
boundary.

Database integration tests must initialize the required
schema and test fixtures.

Do not connect ordinary tests to the development or
production database to resolve missing test tables.

### Slow Annotation Retrieval

Inspect ORM query construction and verify that large
video timeline metadata is not unnecessarily selected
for every annotation.

The repository defers large video metadata during
annotation retrieval where that metadata is not required.

---

## Project Structure

The following shows the principal refactor components.

```text
lx-ai/
├── lx_ai/
│   ├── ai_model/
│   ├── ai_model_config/
│   │   └── train_sandbox_postgres.yaml
│   ├── ai_model_dataset/
│   ├── ai_model_matrics/
│   ├── ai_model_split/
│   ├── ai_model_training/
│   ├── data_validation/
│   ├── integrations/
│   │   └── endoreg_db/
│   │       ├── contracts.py
│   │       ├── database/
│   │       │   └── django_repository.py
│   │       └── media/
│   │           └── legacy_bridge.py
│   ├── scripts/
│   ├── settings/
│   │   ├── settings_base.py
│   │   ├── settings_dev.py
│   │   ├── settings_prod.py
│   │   └── settings_test.py
│   ├── training/
│   ├── utils/
│   │   ├── db_loader_for_model_input.py
│   │   ├── data_loader_for_model_input.py
│   │   ├── data_loader_for_model_training.py
│   │   ├── frame_materializer.py
│   │   └── temporal_frame_sampler.py
│   └── run_training.py
├── libs/
├── tests/
│   ├── conftest.py
│   ├── ai_model/
│   ├── ai_model_config/
│   ├── ai_model_dataset/
│   ├── ai_model_matrics/
│   ├── ai_model_split/
│   ├── data_validation/
│   ├── integration/
│   ├── integrations/
│   │   └── endoreg_db/
│   ├── training/
│   └── utils/
├── data/
├── manage.py
├── devenv.nix
├── secretspec.toml
├── pyproject.toml
├── uv.lock
└── README.md
```

Runtime directories, local databases, generated images,
credentials and training artifacts are environment-specific
and should not be included in public source distributions.

---

## Development and Release Practices

- Branch from `prototype` and open pull requests against `prototype`;
  the daily promotion moves tested commits to `main` ([BRANCHING.md](BRANCHING.md)).
- CI (`.github/workflows/ci.yml`) checks the lockfile, ruff lint and format,
  and runs the test suite with the 70 % coverage gate. mypy runs as a
  separate, not yet blocking job.
- Releases are `v<X.Y.Z>` tags on `main` that match the version in
  `pyproject.toml`. The tag starts `.github/workflows/publish.yml`, which
  runs CI again, builds, publishes to PyPI and creates the GitHub release.
  A manual run of that workflow publishes to TestPyPI. Never upload by hand.
- Keep application changes and test changes traceable.
- Use focused Git commits.
- Inspect package contents before tagging a release.
- Exclude credentials, clinical data and private runtime files.
- Do not publish local databases or generated clinical images.
- Distinguish source-branch changes from published package versions.
- Validate encrypted production workflows independently.

---

## License

MIT License © 2025 AG-Lux

See `LICENSE` for details.
