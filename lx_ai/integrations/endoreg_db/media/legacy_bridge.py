from __future__ import annotations
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
import hashlib

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from endoreg_db.services.hub.deployment import get_deployment_role
from endoreg_db.services.media.export_policy import (
    assert_video_media_export_ready,
)
from endoreg_db.utils.paths import get_runtime_paths
from endoreg_db.utils.encryption.encrypted import MAGIC
from endoreg_db.utils.filesystem.file_operations import (
    ensure_directory,
    safe_unlink_file,
)


if TYPE_CHECKING:
    from endoreg_db.models import VideoFile

from endoreg_db.utils.storage_streaming import field_file_size, iter_field_file_bytes


def _path_is_encrypted(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def _resolve_dev_plaintext_video(
    video: VideoFile,
) -> Path | None:
    """
    Resolve explicitly permitted local plaintext development media.

    Production and encrypted artifacts retain the existing
    protected storage workflow.
    """

    if not getattr(
        settings,
        "LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA",
        False,
    ):
        return None

    if not settings.DEBUG:
        return None

    if os.environ.get("DJANGO_SETTINGS_MODULE") != ("lx_ai.settings.settings_dev"):
        return None

    if get_deployment_role() != "standalone":
        return None

    processed_file = video.processed_file

    if not processed_file or not processed_file.name:
        return None

    from endoreg_db.export.frames.export_frames_with_labels import (
        _resolve_processed_video_source_path,
    )

    source_path = _resolve_processed_video_source_path(video)

    if source_path is None:
        return None

    source_path = source_path.resolve(strict=True)

    allowed_root = get_runtime_paths().anonym_video.resolve(strict=True)

    if not source_path.is_relative_to(allowed_root):
        raise ValueError(
            "Development video is outside the permitted "
            f"processed-video directory: video_id={video.pk}"
        )

    if not source_path.is_file():
        raise FileNotFoundError(f"Processed video is not a regular file: {source_path}")

    with source_path.open("rb") as source:
        header = source.read(12)

    # Encrypted artifacts must use the existing storage workflow.
    if header.startswith(MAGIC):
        return None

    # Restrict this development exception to MP4 artifacts.
    if source_path.suffix.lower() != ".mp4":
        return None

    # Check the expected ISO Base Media File Format signature.
    if len(header) < 12 or header[4:8] != b"ftyp":
        raise ValueError(f"Unrecognized plaintext MP4: video_id={video.pk}")

    return source_path


def _assert_dev_plaintext_video_ready(
    video: VideoFile,
    source_path: Path,
) -> str:
    """
    Verify local development media without initializing
    encrypted storage.

    Preserve the shared Endoreg DB approval policy and
    independently verify the actual plaintext content.
    """

    # Retain all existing approval and readiness checks.
    canonical_hash = assert_video_media_export_ready(
        video,
        verify_content=False,
    )

    # Perform actual content verification directly against
    # the resolved plaintext artifact.
    with source_path.open("rb") as source:
        actual_hash = hashlib.file_digest(
            source,
            "sha256",
        ).hexdigest()

    if actual_hash != canonical_hash:
        raise ValueError(
            "Development plaintext video integrity check failed: "
            f"video_id={video.pk}, "
            f"expected={canonical_hash}, "
            f"actual={actual_hash}"
        )

    return canonical_hash


'''@contextmanager
def _validated_processed_video_path(
    video: VideoFile,
) -> Iterator[Path]:
    """
    Select the permitted media workflow and validate the
    artifact before making it available for extraction.
    """

    dev_path = _resolve_dev_plaintext_video(video)

    if dev_path is not None:
        canonical_hash = _assert_dev_plaintext_video_ready(
            video,
            dev_path,
        )

        print(
            "[FRAME MATERIALIZATION] "
            f"Development plaintext video={video.pk}"
        )

        print(
            "[FRAME MATERIALIZATION] "
            f"Content integrity verified: {canonical_hash}"
        )

        yield dev_path
        return

    # Preserve the existing encrypted/production workflow.
    assert_video_media_export_ready(video)

    with plaintext_processed_video_path(video) as source_path:
        yield source_path'''


@contextmanager
def _validated_processed_video_path(
    video: VideoFile,
) -> Iterator[Path]:
    """
    Select the permitted media workflow and validate the
    artifact before making it available for extraction.

    For explicitly permitted plaintext development media,
    temporarily associate the processed FieldFile instance
    with local filesystem storage.

    Production storage and canonical timeline verification
    remain unchanged.
    """

    dev_path = _resolve_dev_plaintext_video(video)

    if dev_path is not None:
        canonical_hash = _assert_dev_plaintext_video_ready(
            video,
            dev_path,
        )

        processed_file = video.processed_file

        # Preserve the original storage association.
        original_storage = processed_file.storage

        # Resolve the storage root from the existing runtime
        # configuration rather than a hardcoded machine path.
        storage_root = get_runtime_paths().anonym_video.resolve(strict=True).parent

        local_storage = FileSystemStorage(
            location=str(storage_root),
        )

        # Ensure the database-relative file reference resolves
        # to exactly the artifact that was already validated.
        resolved_storage_path = Path(local_storage.path(processed_file.name)).resolve(
            strict=True
        )

        if resolved_storage_path != dev_path:
            raise ValueError(
                "Development storage path mismatch: "
                f"video_id={video.pk}, "
                f"expected={dev_path}, "
                f"resolved={resolved_storage_path}"
            )

        print(f"[FRAME MATERIALIZATION] Development plaintext video={video.pk}")

        print(f"[FRAME MATERIALIZATION] Content integrity verified: {canonical_hash}")

        try:
            # Change only this FieldFile instance.
            # Do not change the Django model field definition
            # or global storage configuration.
            processed_file.storage = local_storage

            print(
                "[FRAME MATERIALIZATION] Scoped development filesystem storage active"
            )

            yield dev_path

        finally:
            # Restore the original storage even when extraction
            # raises an exception or training is interrupted.
            processed_file.storage = original_storage

        return

    # Preserve the existing encrypted/production workflow.
    assert_video_media_export_ready(video)

    with plaintext_processed_video_path(video) as source_path:
        yield source_path


def _field_file_is_encrypted(
    video: VideoFile,
    source_path: Path | None,
) -> bool:
    processed_file = getattr(video, "processed_file", None)
    storage = getattr(processed_file, "storage", None)

    if processed_file and storage and hasattr(storage, "is_encrypted"):
        try:
            return bool(storage.is_encrypted(processed_file.name))

        except (OSError, ValueError, NotImplementedError):
            # Fall back to checking the local file's encryption header.
            pass

    return bool(
        source_path and source_path.exists() and _path_is_encrypted(source_path)
    )


"""def _field_file_is_encrypted(video: VideoFile, source_path: Path | None) -> bool:
    processed_file = getattr(video, "processed_file", None)
    storage = getattr(processed_file, "storage", None)

    if processed_file and storage and hasattr(storage, "is_encrypted"):
        try:
            return bool(storage.is_encrypted(processed_file.name))
        except (OSError, ValueError, NotImplementedError):
            # Fall back to checking the local file's encryption header.
            pass

    return bool(
        source_path and source_path.exists() and _path_is_encrypted(source_path)
    )"""


def _encryption_key_configured() -> bool:
    key_value = os.environ.get("LX_ANNOTATE_MASTER_KEY", "").strip()
    key_file = os.environ.get("LX_ANNOTATE_MASTER_KEY_FILE", "").strip()

    return bool(key_value or (key_file and Path(key_file).expanduser().is_file()))


def _require_encryption_key_for_video(video: VideoFile) -> None:
    if _encryption_key_configured():
        return

    raise RuntimeError(
        "VideoFile.processed_file appears to be encrypted, but no readable "
        "LX_ANNOTATE_MASTER_KEY or LX_ANNOTATE_MASTER_KEY_FILE is configured. "
        f"video_id={video.pk}. Local plaintext videos do not require this key, "
        "but encrypted videos and production lx-ai runs must use the same "
        "application master key that was used by lx-annotate/endoreg-db."
    )


def _plaintext_tmp_dir() -> Path | None:
    raw = os.environ.get("ENDOREG_DB_PLAINTEXT_TMP_DIR", "").strip()
    if not raw:
        return None

    return ensure_directory(Path(raw).expanduser().resolve())


@contextmanager
def _materialized_plaintext_field_file_for_lxai(
    field_file,
    *,
    suffix: str = "",
    prefix: str = "lx-ai-fieldfile-",
) -> Iterator[Path]:
    tmp_root = _plaintext_tmp_dir()
    size = field_file_size(field_file)

    with NamedTemporaryFile(
        mode="wb",
        prefix=prefix,
        suffix=suffix,
        dir=str(tmp_root) if tmp_root is not None else None,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        for chunk in iter_field_file_bytes(field_file, start=0, end=size - 1):
            tmp.write(chunk)

    try:
        yield tmp_path
    finally:
        safe_unlink_file(tmp_path, missing_ok=True)


@contextmanager
def plaintext_processed_video_path(video: VideoFile) -> Iterator[Path]:
    """Yield an FFmpeg-readable processed video path.

    Plaintext local files are reused.
    Encrypted files are materialized through EndoRegDB storage streaming.
    Temporary plaintext files are cleaned up automatically.
    """

    processed_file = getattr(video, "processed_file", None)

    if not processed_file or not getattr(processed_file, "name", None):
        raise FileNotFoundError(
            f"processed video artifact missing for video={video.pk}"
        )

    from endoreg_db.export.frames.export_frames_with_labels import (
        _resolve_processed_video_source_path,
    )

    source_path = _resolve_processed_video_source_path(video)

    # Do not send an encrypted local file directly to FFmpeg.
    source_is_encrypted = _field_file_is_encrypted(video, source_path)

    # Reuse only an existing plaintext file.
    if source_path is not None and source_path.exists() and not source_is_encrypted:
        yield source_path
        return

    # Preserve the prototype's encryption-key requirement.
    if source_is_encrypted or source_path is None or not source_path.exists():
        _require_encryption_key_for_video(video)

    suffix = Path(str(processed_file.name)).suffix or ".mp4"

    # Preserve the configured plaintext temporary directory
    # and the original automatic cleanup behavior.
    with _materialized_plaintext_field_file_for_lxai(
        processed_file,
        suffix=suffix,
        prefix=f"lx-ai-video-{video.pk}-",
    ) as plaintext_path:
        # Fail safely if EndoRegDB did not return decrypted bytes.
        if _path_is_encrypted(plaintext_path):
            raise RuntimeError(
                "EndoRegDB returned encrypted video content instead "
                f"of plaintext for video_id={video.pk}."
            )

        yield plaintext_path


def materialize_frames_for_lxai_annotations(
    *,
    annotation_ids: list[int],
    output_root: Path | str,
    fps: float | None,
    ext: str = "jpg",
    quality: int = 2,
    overwrite: bool = False,
) -> dict[int, str]:
    from endoreg_db.export.frames.export_frames_with_labels import (
        _extract_and_move_transcoded_frames,
        _frame_pk_filename,
    )
    from endoreg_db.models import ImageClassificationAnnotation, VideoFile

    """
    lx-ai owned frame materialization bridge.

    Keeps endoreg-db unchanged but reuses:
    - endoreg-db ORM models
    - endoreg-db export readiness checks
    - endoreg-db encrypted storage decryption helper
    - endoreg-db FFmpeg frame extraction/mapping helper

      Supports explicitly permitted local plaintext
    development media while preserving the existing
    protected production media workflow.
    """
    root = ensure_directory(Path(output_root))

    annotations = (
        ImageClassificationAnnotation.objects.filter(pk__in=annotation_ids)
        .select_related("frame")
        .order_by("frame__video_id", "frame_id", "id")
    )

    video_frame_pks: dict[int, set[int]] = {}
    annotation_to_frame: dict[int, tuple[int, int]] = {}

    for ann in annotations.iterator(chunk_size=2000):
        if ann.frame_id is None or ann.frame is None or ann.frame.video_id is None:
            continue

        video_id = int(ann.frame.video_id)
        frame_pk = int(ann.frame_id)

        video_frame_pks.setdefault(video_id, set()).add(frame_pk)
        annotation_to_frame[int(ann.pk)] = (video_id, frame_pk)

    if not video_frame_pks:
        return {}

    for video in VideoFile.objects.filter(pk__in=video_frame_pks.keys()).order_by("pk"):
        frame_dir = ensure_directory(root / f"video_{video.pk}")

        with _validated_processed_video_path(video) as source_path:
            _extract_and_move_transcoded_frames(
                video,
                source_path=source_path,
                frame_dir=frame_dir,
                frame_pks=video_frame_pks.get(int(video.pk)),
                fps=fps,
                quality=quality,
                ext=ext,
                overwrite=overwrite,
            )

            expected_frame_pks = video_frame_pks.get(int(video.pk), set())
            missing_frame_paths = [
                frame_dir / _frame_pk_filename(frame_pk, ext)
                for frame_pk in sorted(expected_frame_pks)
                if not (frame_dir / _frame_pk_filename(frame_pk, ext)).exists()
            ]

            if missing_frame_paths:
                preview = [str(path) for path in missing_frame_paths[:20]]
                raise FileNotFoundError(
                    f"Frame materialization failed for video={video.pk}. "
                    f"Missing {len(missing_frame_paths)} generated frames after "
                    f"endoreg-db extraction fallback. First missing: {preview}"
                )

    out: dict[int, str] = {}

    for annotation_id, (video_id, frame_pk) in annotation_to_frame.items():
        path = root / f"video_{video_id}" / _frame_pk_filename(frame_pk, ext)

        if path.is_file():
            out[annotation_id] = str(path)

    return out
