from __future__ import annotations

from copy import deepcopy

import pytest

from lx_ai.utils.temporal_frame_sampler import (
    sample_annotations_temporally,
)


def ann(
    *,
    annotation_id: int,
    frame_id: int,
    video_id: int,
    frame_number: int,
    label_id: int,
    value: bool | None = True,
) -> dict:
    """Construct a synthetic annotation matching the repository contract."""

    return {
        "annotation_id": annotation_id,
        "value": value,
        "label": {
            "id": label_id,
            "name": f"label_{label_id}",
        },
        "frame": {
            "id": frame_id,
            "video_id": video_id,
            "frame_number": frame_number,
        },
    }


def frame_ids(rows: list[dict]) -> set[int]:
    return {int(row["frame"]["id"]) for row in rows}


def sample(rows: list[dict], **overrides) -> list[dict]:
    """Run the sampler using explicit, reproducible defaults."""

    options = {
        "enabled": True,
        "max_frames_per_sequence": 5,
        "min_distance_frames": 1,
        "sequence_gap_frames": 250,
        "split_on_label_change": False,
        "rare_label_aware": True,
    }

    options.update(overrides)

    return sample_annotations_temporally(
        rows,
        **options,
    )


def test_sampler_disabled_returns_original_annotations():
    """Disabled sampling preserves the complete annotation input."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=10,
            video_id=1,
            frame_number=100,
            label_id=1,
        ),
        ann(
            annotation_id=2,
            frame_id=11,
            video_id=1,
            frame_number=101,
            label_id=1,
        ),
    ]

    result = sample(rows, enabled=False)

    assert result == rows, "Disabled sampling unexpectedly modified annotations."


def test_sampler_keeps_all_annotations_for_selected_frame():
    """Selected frames retain their complete multilabel annotations."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=10,
            video_id=1,
            frame_number=100,
            label_id=1,
        ),
        ann(
            annotation_id=2,
            frame_id=10,
            video_id=1,
            frame_number=100,
            label_id=2,
        ),
        ann(
            annotation_id=3,
            frame_id=11,
            video_id=1,
            frame_number=101,
            label_id=1,
        ),
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
    )

    assert frame_ids(result) == {10}, (
        f"Expected multilabel frame 10, received {frame_ids(result)}."
    )

    assert result == rows[:2], "Sampling removed annotations from the selected frame."


def test_sampler_limits_frames_per_sequence():
    """Continuous sequences respect the configured frame limit."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=1000 + i,
            video_id=1,
            frame_number=100 + i,
            label_id=1,
        )
        for i in range(20)
    ]

    result = sample(
        rows,
        max_frames_per_sequence=5,
        sequence_gap_frames=999,
    )

    assert len(frame_ids(result)) == 5, (
        f"Expected exactly five eligible frames, received {len(frame_ids(result))}."
    )


def test_sampler_preserves_short_sequences():
    """Sequences below the limit retain their original frames."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=10,
            video_id=1,
            frame_number=100,
            label_id=1,
        ),
        ann(
            annotation_id=2,
            frame_id=11,
            video_id=1,
            frame_number=101,
            label_id=1,
        ),
    ]

    result = sample(
        rows,
        max_frames_per_sequence=5,
        min_distance_frames=50,
    )

    assert result == rows, "Short-sequence preservation contract was violated."


def test_sampler_splits_sequences_by_temporal_gap():
    """A temporal gap creates independently sampled sequences."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=10 + i,
            video_id=1,
            frame_number=number,
            label_id=1,
        )
        for i, number in enumerate(
            [100, 101, 1000, 1001],
            start=1,
        )
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
        sequence_gap_frames=250,
    )

    numbers = {row["frame"]["frame_number"] for row in result}

    assert numbers == {100, 1000}, (
        f"Expected one frame from each temporal sequence, received {numbers}."
    )


def test_sampler_splits_sequences_by_label_change():
    """Changes in positive labels create separate sequences."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=10 + i,
            video_id=1,
            frame_number=100 + i,
            label_id=label_id,
        )
        for i, label_id in enumerate(
            [1, 1, 2, 2],
            start=1,
        )
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
        split_on_label_change=True,
    )

    labels = {row["label"]["id"] for row in result}

    assert len(frame_ids(result)) == 2, (
        "Label transitions did not produce two sequences."
    )

    assert labels == {1, 2}, f"Expected both label groups, received {labels}."


def test_sampler_respects_min_distance_between_selected_frames():
    """Oversized sequences enforce minimum temporal spacing."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=1000 + i,
            video_id=1,
            frame_number=100 + i,
            label_id=1,
        )
        for i in range(20)
    ]

    result = sample(
        rows,
        max_frames_per_sequence=5,
        min_distance_frames=5,
        sequence_gap_frames=999,
    )

    numbers = sorted({row["frame"]["frame_number"] for row in result})

    assert len(numbers) == 4, (
        f"Expected four temporally eligible frames, received {numbers}."
    )

    for left, right in zip(numbers, numbers[1:]):
        assert right - left >= 5, (
            f"Temporal spacing violated: "
            f"left={left}, right={right}, "
            f"distance={right - left}, required=5."
        )


def test_sampler_handles_multiple_videos_independently():
    """Each video receives an independent sampling decision."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=100 + i,
            video_id=video_id,
            frame_number=number,
            label_id=1,
        )
        for i, (video_id, number) in enumerate(
            [
                (1, 100),
                (1, 101),
                (2, 100),
                (2, 101),
            ],
            start=1,
        )
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
    )

    videos = {row["frame"]["video_id"] for row in result}

    assert videos == {1, 2}, f"Sampling lost a video: selected={videos}."

    assert len(frame_ids(result)) == 2, "Expected one selected frame per video."


def test_sampler_prefers_multilabel_frame_when_rare_label_aware():
    """Rare-label-aware sampling prioritizes informative frames."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=10,
            video_id=1,
            frame_number=100,
            label_id=1,
        ),
        ann(
            annotation_id=2,
            frame_id=11,
            video_id=1,
            frame_number=200,
            label_id=1,
        ),
        ann(
            annotation_id=3,
            frame_id=11,
            video_id=1,
            frame_number=200,
            label_id=2,
        ),
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
        rare_label_aware=True,
    )

    assert frame_ids(result) == {11}, (
        f"Expected informative frame 11, received {frame_ids(result)}."
    )

    assert result == rows[1:], "Rare-label sampling lost multilabel annotations."


def test_sampler_returns_original_when_frame_metadata_missing():
    """Completely ungroupable input preserves the existing fallback."""

    rows = [
        {
            "annotation_id": 1,
            "value": True,
            "label": {
                "id": 1,
                "name": "water_jet",
            },
            "frame": {},
        }
    ]

    assert sample(rows) == rows, "The existing missing-metadata fallback changed."


def test_sampler_preserves_frame_zero():
    """Frame number zero remains a valid temporal coordinate."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=100,
            video_id=1,
            frame_number=0,
            label_id=1,
        ),
        ann(
            annotation_id=2,
            frame_id=101,
            video_id=1,
            frame_number=1,
            label_id=1,
        ),
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
    )

    assert frame_ids(result) == {100}, (
        f"Zero-based frame regression: "
        f"expected frame 100, "
        f"received {frame_ids(result)}."
    )

    assert result[0]["frame"]["frame_number"] == 0, (
        "Frame number zero was lost or transformed."
    )


def test_sampler_preserves_negative_and_unknown_annotations():
    """Selected frames retain positive, negative and unknown labels."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=100,
            video_id=1,
            frame_number=0,
            label_id=1,
            value=True,
        ),
        ann(
            annotation_id=2,
            frame_id=100,
            video_id=1,
            frame_number=0,
            label_id=2,
            value=False,
        ),
        ann(
            annotation_id=3,
            frame_id=100,
            video_id=1,
            frame_number=0,
            label_id=3,
            value=None,
        ),
        ann(
            annotation_id=4,
            frame_id=101,
            video_id=1,
            frame_number=1,
            label_id=1,
            value=True,
        ),
    ]

    result = sample(
        rows,
        max_frames_per_sequence=1,
    )

    assert result == rows[:3], "Selected frame lost negative or unknown annotations."

    assert [row["value"] for row in result] == [
        True,
        False,
        None,
    ], "Sampling changed annotation-value semantics."


def test_sampler_is_deterministic():
    """Identical input and configuration produce identical output."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=100 + i,
            video_id=1,
            frame_number=i,
            label_id=1,
        )
        for i in range(20)
    ]

    first = sample(rows)
    second = sample(rows)

    assert first == second, "Temporal sampling is not deterministic."


def test_sampler_does_not_mutate_input():
    """Sampling does not modify the repository annotation dictionaries."""

    rows = [
        ann(
            annotation_id=i,
            frame_id=100 + i,
            video_id=1,
            frame_number=i,
            label_id=1,
        )
        for i in range(10)
    ]

    original = deepcopy(rows)

    sample(
        rows,
        max_frames_per_sequence=2,
    )

    assert rows == original, "Sampling unexpectedly mutated the input DTOs."


def test_sampler_handles_empty_input():
    """Empty datasets produce an empty sampling result."""

    assert sample([]) == [], "Empty input must produce empty output."


@pytest.mark.parametrize("limit", [0, -1, -10])
def test_sampler_nonpositive_limit_preserves_input(limit):
    """Nonpositive limits preserve the existing no-sampling fallback."""

    rows = [
        ann(
            annotation_id=1,
            frame_id=100,
            video_id=1,
            frame_number=0,
            label_id=1,
        )
    ]

    assert (
        sample(
            rows,
            max_frames_per_sequence=limit,
        )
        == rows
    ), f"Unexpected fallback behaviour for limit={limit}."


def test_sampler_accepts_top_level_frame_number_fallback():
    """Legacy top-level frame coordinates remain supported."""

    row = ann(
        annotation_id=1,
        frame_id=100,
        video_id=1,
        frame_number=0,
        label_id=1,
    )

    row["frame_number"] = row["frame"].pop("frame_number")

    assert sample([row]) == [row], (
        "Legacy frame-number fallback is no longer supported."
    )
