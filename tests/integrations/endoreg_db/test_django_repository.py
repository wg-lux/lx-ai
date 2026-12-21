from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from django.db import DatabaseError

from lx_ai.integrations.endoreg_db.database.django_repository import (
    DjangoORMRepository,
)

from lx_ai.integrations.endoreg_db.exceptions import (
    EndoRegDBConnectionError,
    EndoRegDBDataError,
)


@pytest.fixture
def repository_models(monkeypatch):
    """Provide isolated ORM model doubles without a live database."""

    dataset_model = MagicMock(
        name="AIDataSet",
    )

    labelset_model = MagicMock(
        name="LabelSet",
    )

    monkeypatch.setattr(
        DjangoORMRepository,
        "_get_endoreg_models",
        staticmethod(
            lambda: (
                dataset_model,
                labelset_model,
            )
        ),
    )

    return dataset_model, labelset_model


def test_missing_dataset_returns_empty_annotations(
    repository_models,
):
    """Missing datasets preserve the existing empty-result contract."""

    dataset_model, _ = repository_models

    dataset_model.objects.filter.return_value.first.return_value = None

    result = DjangoORMRepository().get_annotations(2)

    assert result == [], f"Missing dataset returned unexpected data: {result!r}."

    dataset_model.objects.filter.assert_called_once_with(
        pk=2,
    )


def test_annotation_query_defers_large_video_metadata(
    repository_models,
):
    """Annotation retrieval excludes large canonical timeline metadata."""

    dataset_model, _ = repository_models

    dataset = MagicMock(
        name="Dataset",
    )

    dataset.pk = 2

    dataset_model.objects.filter.return_value.first.return_value = dataset

    queryset = dataset.get_image_annotations_queryset.return_value

    filtered = queryset.filter.return_value

    related = filtered.select_related.return_value

    deferred = related.defer.return_value

    deferred.iterator.return_value = iter([])

    result = DjangoORMRepository().get_annotations(2)

    assert result == []

    queryset.filter.assert_called_once_with(
        frame__isnull=False,
        frame__video__isnull=False,
        label__isnull=False,
    )

    filtered.select_related.assert_called_once_with(
        "frame",
        "frame__video",
        "label",
    )

    related.defer.assert_called_once_with(
        "frame__video__meta",
    )

    deferred.iterator.assert_called_once_with(
        chunk_size=2000,
    )


def test_annotation_query_database_error_is_translated(
    repository_models,
):
    """Database failures retain the dataset-specific integration context."""

    dataset_model, _ = repository_models

    dataset_model.objects.filter.side_effect = DatabaseError(
        "Synthetic database failure"
    )

    with pytest.raises(
        EndoRegDBConnectionError,
        match="dataset 2",
    ) as exc_info:
        DjangoORMRepository().get_annotations(2)

    assert isinstance(
        exc_info.value.__cause__,
        DatabaseError,
    ), "The original database exception was not preserved."


def test_labelset_query_preserves_id_version_and_order(
    repository_models,
):
    """Labelsets preserve prototype-compatible numeric label ordering."""

    _, labelset_model = repository_models

    labelset = MagicMock(
        name="LabelSetInstance",
    )

    labelset.pk = 2
    labelset.version = 2

    labelset_model.objects.filter.return_value.first.return_value = labelset

    labelset.labels.all.return_value.order_by.return_value = [
        SimpleNamespace(
            pk=1,
            name="water_jet",
        ),
        SimpleNamespace(
            pk=2,
            name="instrument",
        ),
        SimpleNamespace(
            pk=3,
            name="outside",
        ),
    ]

    result = DjangoORMRepository().get_labelset(
        labelset_id=2,
        labelset_version=2,
    )

    labelset_model.objects.filter.assert_called_once_with(
        pk=2,
        version=2,
    )

    labelset.labels.all.return_value.order_by.assert_called_once_with(
        "id",
    )

    assert result == {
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
    }, f"Unexpected labelset DTO: {result!r}."


def test_missing_labelset_is_rejected(
    repository_models,
):
    """Missing labelset versions cannot silently enter training."""

    _, labelset_model = repository_models

    labelset_model.objects.filter.return_value.first.return_value = None

    with pytest.raises(
        EndoRegDBDataError,
        match="Labelset 2, version 2",
    ):
        DjangoORMRepository().get_labelset(
            labelset_id=2,
            labelset_version=2,
        )


def test_empty_labelset_is_rejected(
    repository_models,
):
    """Labelsets without labels fail before model construction."""

    _, labelset_model = repository_models

    labelset = MagicMock()

    labelset.pk = 2
    labelset.version = 2

    labelset_model.objects.filter.return_value.first.return_value = labelset

    labelset.labels.all.return_value.order_by.return_value = []

    with pytest.raises(
        EndoRegDBDataError,
        match="contains no labels",
    ):
        DjangoORMRepository().get_labelset(
            labelset_id=2,
            labelset_version=2,
        )


def test_labelset_database_error_is_translated(
    repository_models,
):
    """Labelset retrieval failures expose a meaningful integration error."""

    _, labelset_model = repository_models

    labelset_model.objects.filter.side_effect = DatabaseError(
        "Synthetic database failure"
    )

    with pytest.raises(
        EndoRegDBConnectionError,
        match="labelset 2, version 2",
    ) as exc_info:
        DjangoORMRepository().get_labelset(
            labelset_id=2,
            labelset_version=2,
        )

    assert isinstance(
        exc_info.value.__cause__,
        DatabaseError,
    )
