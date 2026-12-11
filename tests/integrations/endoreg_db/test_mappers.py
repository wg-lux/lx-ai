from __future__ import annotations

import pytest

from lx_ai.integrations.endoreg_db.database.mappers import (
    frame_to_dto,
    label_to_dto,
    labelset_to_dto,
)

from lx_ai.integrations.endoreg_db.exceptions import (
    EndoRegDBDataError,
)


def test_frame_mapper_preserves_zero_based_coordinates():
    """Frame DTO normalization preserves zero-based frame numbers."""

    result = frame_to_dto(
        {
            "id": 100,
            "video_id": 1,
            "frame_number": 0,
            "timestamp": 0.0,
            "video_fps": 60,
        }
    )

    assert result["frame_number"] == 0, (
        "Frame DTO normalization lost frame number zero."
    )

    assert result["timestamp"] == 0.0
    assert result["video_fps"] == 60.0
    assert result["video_id"] == 1


@pytest.mark.parametrize(
    "path_key",
    ["file_path", "frame_dir"],
)
def test_frame_mapper_preserves_legacy_path_aliases(path_key):
    """Both frame-directory aliases normalize to the same DTO path."""

    result = frame_to_dto(
        {
            "id": 100,
            "video_id": 1,
            path_key: "frames/video_1",
        }
    )

    assert result["file_path"] == "frames/video_1", (
        f"Legacy file_path alias lost for {path_key}."
    )

    assert result["frame_dir"] == "frames/video_1", (
        f"Canonical frame_dir alias lost for {path_key}."
    )


def test_frame_mapper_preserves_media_metadata():
    """Media references and resolved paths survive DTO normalization."""

    source = {
        "id": 100,
        "video_id": 1,
        "frame_number": 0,
        "timestamp": 0.0,
        "relative_path": "frame_100.jpg",
        "frame_dir": "frames/video_1",
        "video_uuid": "synthetic-video-uuid",
        "processed_file": ("processed_videos_final/video.mp4"),
        "video_fps": 59.8,
        "old_examination_id": 20,
        "resolved_frame_path": ("/synthetic/frames/frame_100.jpg"),
    }

    result = frame_to_dto(source)

    for key, expected in source.items():
        assert result[key] == expected, (
            f"Frame DTO field {key!r} changed: "
            f"expected={expected!r}, "
            f"actual={result[key]!r}."
        )


def test_frame_mapper_preserves_optional_unknown_values():
    """Unavailable optional metadata remains None."""

    result = frame_to_dto(
        {
            "id": 100,
            "video_id": 1,
        }
    )

    optional_fields = [
        "frame_number",
        "timestamp",
        "relative_path",
        "file_path",
        "frame_dir",
        "video_uuid",
        "processed_file",
        "video_fps",
        "old_examination_id",
    ]

    for field in optional_fields:
        assert result[field] is None, (
            f"Optional field {field!r} was fabricated: actual={result[field]!r}."
        )


@pytest.mark.parametrize(
    "invalid_id",
    [None, True, False, "100", 100.5],
)
def test_frame_mapper_rejects_invalid_identifiers(invalid_id):
    """Invalid frame identifiers fail DTO validation."""

    with pytest.raises(
        EndoRegDBDataError,
        match="Required integer field",
    ):
        frame_to_dto(
            {
                "id": invalid_id,
                "video_id": 1,
            }
        )


@pytest.mark.parametrize(
    "invalid_number",
    [True, False, "0", 0.5],
)
def test_frame_mapper_rejects_invalid_frame_numbers(
    invalid_number,
):
    """Frame numbers must be integers or None."""

    with pytest.raises(
        EndoRegDBDataError,
        match="Expected integer or None",
    ):
        frame_to_dto(
            {
                "id": 100,
                "video_id": 1,
                "frame_number": invalid_number,
            }
        )


@pytest.mark.parametrize(
    "invalid_fps",
    [True, False, "50.0", []],
)
def test_frame_mapper_rejects_invalid_fps(invalid_fps):
    """Video FPS must be numeric or None."""

    with pytest.raises(
        EndoRegDBDataError,
        match="Expected numeric value or None",
    ):
        frame_to_dto(
            {
                "id": 100,
                "video_id": 1,
                "video_fps": invalid_fps,
            }
        )


def test_frame_mapper_rejects_invalid_resolved_path():
    """Resolved frame paths must be strings."""

    with pytest.raises(
        EndoRegDBDataError,
        match="resolved_frame_path must be a string",
    ):
        frame_to_dto(
            {
                "id": 100,
                "video_id": 1,
                "resolved_frame_path": 123,
            }
        )


def test_label_mapper_preserves_label_identity():
    """Label DTOs preserve the original identifier and name."""

    result = label_to_dto(
        {
            "id": 7,
            "name": "instrument",
        }
    )

    assert result == {
        "id": 7,
        "name": "instrument",
    }, f"Unexpected label DTO: {result!r}."


@pytest.mark.parametrize(
    "invalid_name",
    [None, "", "   ", 100],
)
def test_label_mapper_rejects_invalid_names(invalid_name):
    """Missing and empty label names are rejected."""

    with pytest.raises(
        EndoRegDBDataError,
        match="Required string field",
    ):
        label_to_dto(
            {
                "id": 7,
                "name": invalid_name,
            }
        )


def test_labelset_mapper_preserves_version_and_label_order():
    """Labelset normalization preserves model-output ordering."""

    source = {
        "id": 2,
        "version": 2,
        "labels": [
            {
                "id": 1,
                "name": "water_jet",
            },
            {
                "id": 2,
                "name": "instrument",
            },
            {
                "id": 3,
                "name": "outside",
            },
        ],
    }

    result = labelset_to_dto(source)

    assert result == source, (
        f"Labelset identity, version or order changed: "
        f"expected={source!r}, actual={result!r}."
    )


@pytest.mark.parametrize(
    "invalid_labels",
    [None, [], {}, "instrument"],
)
def test_labelset_mapper_rejects_empty_or_invalid_labels(
    invalid_labels,
):
    """Invalid labelsets fail before dataset construction."""

    with pytest.raises(
        EndoRegDBDataError,
        match="Labelset contains no labels",
    ):
        labelset_to_dto(
            {
                "id": 2,
                "version": 2,
                "labels": invalid_labels,
            }
        )


def test_labelset_mapper_rejects_invalid_label_entry():
    """Every labelset entry must contain structured label data."""

    with pytest.raises(
        EndoRegDBDataError,
        match="invalid label entry",
    ):
        labelset_to_dto(
            {
                "id": 2,
                "version": 2,
                "labels": ["instrument"],
            }
        )
