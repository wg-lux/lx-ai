from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from lx_ai.integrations.endoreg_db.contracts import (
    FrameMaterializer,
)

from lx_ai.utils.frame_materializer import (
    ensure_training_frames_available,
)


# ============================================================
# MULTILABEL FRAME MATERIALIZATION
# ============================================================


def test_frame_materializer_reuses_same_frame_path_for_multilabel_annotations():
    """
    Multiple annotations belonging to the same frame must
    receive the same resolved materialized image path.
    """

    output_root = Path("/synthetic-test-output")

    expected_path = str(output_root / "video_2" / "frame_55.jpg")

    materializer = Mock(spec=FrameMaterializer)

    materializer.materialize_frames.return_value = {
        101: expected_path,
        102: expected_path,
    }

    annotations = [
        {
            "annotation_id": 101,
            "label_id": 1,
            "frame": {},
        },
        {
            "annotation_id": 102,
            "label_id": 2,
            "frame": {},
        },
        {},
    ]

    result = ensure_training_frames_available(
        annotations,
        output_root=output_root,
        fps=50.0,
        ext="jpg",
        overwrite=False,
        materializer=materializer,
    )

    materializer.materialize_frames.assert_called_once_with(
        annotation_ids=[101, 102],
        output_root=output_root,
        fps=50.0,
        ext="jpg",
        overwrite=False,
    )

    assert result[0]["frame"]["resolved_frame_path"] == expected_path, (
        "Annotation 101 received an incorrect materialized path."
    )

    assert result[1]["frame"]["resolved_frame_path"] == expected_path, (
        "Annotation 102 received an incorrect materialized path."
    )

    assert (
        result[0]["frame"]["resolved_frame_path"]
        == result[1]["frame"]["resolved_frame_path"]
    ), (
        "Multilabel annotations belonging to the same frame "
        "received different materialized image paths."
    )

    assert result[0]["label_id"] == 1, (
        "Materialization modified the first annotation label."
    )

    assert result[1]["label_id"] == 2, (
        "Materialization modified the second annotation label."
    )

    assert result[2] == {}, (
        "An annotation without an identifier was unexpectedly modified."
    )


# ============================================================
# EMPTY INPUT AND MISSING IDENTIFIERS
# ============================================================


@pytest.mark.parametrize(
    "annotations",
    [
        [],
        [{}],
        [{"annotation_id": None, "frame": {}}],
    ],
)
def test_frame_materializer_skips_input_without_annotation_ids(
    annotations,
):
    """
    Input without valid annotation identifiers must not
    trigger media extraction or database operations.
    """

    materializer = Mock(spec=FrameMaterializer)

    original = deepcopy(annotations)

    result = ensure_training_frames_available(
        annotations,
        output_root=Path("/synthetic-test-output"),
        materializer=materializer,
    )

    assert result == original, "Input without annotation identifiers was modified."

    materializer.materialize_frames.assert_not_called()


# ============================================================
# NATIVE TIMESTAMP EXTRACTION CONFIGURATION
# ============================================================


def test_frame_materializer_preserves_native_fps_configuration():
    """
    A None FPS configuration must reach the media adapter
    unchanged, without forcing a fixed extraction rate.
    """

    materializer = Mock(spec=FrameMaterializer)

    output_root = Path("/synthetic-test-output")

    expected_path = str(output_root / "video_1" / "frame_100.jpg")

    materializer.materialize_frames.return_value = {
        101: expected_path,
    }

    annotations = [
        {
            "annotation_id": 101,
            "frame": {},
        },
    ]

    result = ensure_training_frames_available(
        annotations,
        output_root=output_root,
        fps=None,
        ext="jpg",
        overwrite=False,
        materializer=materializer,
    )

    materializer.materialize_frames.assert_called_once_with(
        annotation_ids=[101],
        output_root=output_root,
        fps=None,
        ext="jpg",
        overwrite=False,
    )

    assert result[0]["frame"]["resolved_frame_path"] == expected_path


# ============================================================
# MATERIALIZATION CONFIGURATION FORWARDING
# ============================================================


@pytest.mark.parametrize("overwrite", [True, False])
@pytest.mark.parametrize("extension", ["jpg", "png"])
def test_frame_materializer_forwards_output_configuration(
    overwrite,
    extension,
):
    """
    Output format, destination and overwrite configuration
    must reach the injected materialization adapter unchanged.
    """

    materializer = Mock(spec=FrameMaterializer)

    output_root = Path("/synthetic-test-output")

    expected_path = str(output_root / "video_1" / f"frame_100.{extension}")

    materializer.materialize_frames.return_value = {
        101: expected_path,
    }

    result = ensure_training_frames_available(
        [
            {
                "annotation_id": 101,
                "frame": {},
            }
        ],
        output_root=output_root,
        fps=50.0,
        ext=extension,
        overwrite=overwrite,
        materializer=materializer,
    )

    materializer.materialize_frames.assert_called_once_with(
        annotation_ids=[101],
        output_root=output_root,
        fps=50.0,
        ext=extension,
        overwrite=overwrite,
    )

    assert result[0]["frame"]["resolved_frame_path"] == expected_path


# ============================================================
# MISSING MATERIALIZED FRAMES
# ============================================================


def test_frame_materializer_rejects_missing_annotation_paths():
    """
    Missing materialized paths must fail explicitly instead
    of falling back to potentially incorrect legacy paths.
    """

    materializer = Mock(spec=FrameMaterializer)

    materializer.materialize_frames.return_value = {
        101: "/synthetic-test-output/video_1/frame_100.jpg",
    }

    annotations = [
        {
            "annotation_id": 101,
            "frame": {
                "file_path": "/legacy/video_1",
            },
        },
        {
            "annotation_id": 102,
            "frame": {
                "file_path": "/legacy/video_1",
            },
        },
    ]

    original = deepcopy(annotations)

    with pytest.raises(FileNotFoundError) as exc_info:
        ensure_training_frames_available(
            annotations,
            output_root=Path("/synthetic-test-output"),
            materializer=materializer,
        )

    message = str(exc_info.value)

    assert "102" in message, (
        f"Missing annotation identifier was not reported: {message}"
    )

    assert "Refusing to fall back" in message, (
        "The unsafe legacy-path fallback rejection was not reported."
    )

    assert annotations == original, (
        "Annotations were partially modified before the "
        "materialization completeness check failed."
    )


# ============================================================
# EXISTING FRAME METADATA
# ============================================================


def test_frame_materializer_preserves_existing_frame_metadata():
    """
    Adding a resolved image path must preserve the original
    frame identity, temporal coordinates and media metadata.
    """

    materializer = Mock(spec=FrameMaterializer)

    expected_path = "/synthetic-test-output/video_2/frame_55.jpg"

    materializer.materialize_frames.return_value = {
        101: expected_path,
    }

    original_frame = {
        "id": 55,
        "video_id": 2,
        "frame_number": 0,
        "timestamp": 0.0,
        "file_path": "/legacy/video_2",
        "relative_path": "frame_55.jpg",
    }

    annotations = [
        {
            "annotation_id": 101,
            "frame": deepcopy(original_frame),
            "label_id": 1,
            "value": True,
        }
    ]

    result = ensure_training_frames_available(
        annotations,
        output_root=Path("/synthetic-test-output"),
        materializer=materializer,
    )

    assert result[0]["frame"] == {
        **original_frame,
        "resolved_frame_path": expected_path,
    }, "Materialization modified existing frame metadata."

    assert result[0]["value"] is True

    assert result[0]["label_id"] == 1


# ============================================================
# ADAPTER ERROR PROPAGATION
# ============================================================


def test_frame_materializer_propagates_adapter_failure():
    """
    Media adapter failures must propagate without silently
    returning unresolved or partially materialized annotations.
    """

    materializer = Mock(spec=FrameMaterializer)

    materializer.materialize_frames.side_effect = RuntimeError(
        "Synthetic media extraction failure"
    )

    annotations = [
        {
            "annotation_id": 101,
            "frame": {},
        }
    ]

    original = deepcopy(annotations)

    with pytest.raises(
        RuntimeError,
        match="Synthetic media extraction failure",
    ):
        ensure_training_frames_available(
            annotations,
            output_root=Path("/synthetic-test-output"),
            materializer=materializer,
        )

    assert annotations == original, "Annotations were modified despite adapter failure."
