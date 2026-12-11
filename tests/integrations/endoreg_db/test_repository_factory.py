from __future__ import annotations

from types import SimpleNamespace

import pytest

from lx_ai.integrations.endoreg_db.database import (
    repository_factory,
)

from lx_ai.integrations.endoreg_db.database.django_repository import (
    DjangoORMRepository,
)

from lx_ai.integrations.endoreg_db.exceptions import (
    EndoRegDBCompatibilityError,
)


@pytest.mark.parametrize(
    ("vendor", "backend"),
    [
        ("postgresql", "postgresql"),
        ("postgresql", "postgres"),
        ("sqlite", "sqlite"),
        ("postgresql", " PostgreSQL "),
        ("sqlite", " SQLITE "),
        ("postgresql", ""),
        ("sqlite", ""),
    ],
)
def test_supported_database_configuration(
    monkeypatch,
    vendor,
    backend,
):
    """Supported Django vendors select the ORM repository."""

    monkeypatch.setattr(
        repository_factory,
        "connection",
        SimpleNamespace(vendor=vendor),
    )

    monkeypatch.setenv(
        "DB_BACKEND",
        backend,
    )

    repository = repository_factory.get_database_repository()

    assert isinstance(
        repository,
        DjangoORMRepository,
    ), (
        f"Incorrect repository selected: "
        f"vendor={vendor!r}, "
        f"backend={backend!r}, "
        f"actual={type(repository).__name__}."
    )


@pytest.mark.parametrize(
    ("vendor", "backend"),
    [
        ("postgresql", "sqlite"),
        ("sqlite", "postgresql"),
        ("sqlite", "postgres"),
    ],
)
def test_backend_mismatch_is_rejected(
    monkeypatch,
    vendor,
    backend,
):
    """Configured and active database backends must agree."""

    monkeypatch.setattr(
        repository_factory,
        "connection",
        SimpleNamespace(vendor=vendor),
    )

    monkeypatch.setenv(
        "DB_BACKEND",
        backend,
    )

    with pytest.raises(
        EndoRegDBCompatibilityError,
        match="DB_BACKEND does not match",
    ):
        repository_factory.get_database_repository()


@pytest.mark.parametrize(
    "vendor",
    ["mysql", "oracle", "unknown"],
)
def test_unsupported_django_vendor_is_rejected(
    monkeypatch,
    vendor,
):
    """Unsupported Django vendors fail before data retrieval."""

    monkeypatch.setattr(
        repository_factory,
        "connection",
        SimpleNamespace(vendor=vendor),
    )

    monkeypatch.delenv(
        "DB_BACKEND",
        raising=False,
    )

    with pytest.raises(
        EndoRegDBCompatibilityError,
        match="Unsupported Django database vendor",
    ):
        repository_factory.get_database_repository()


@pytest.mark.parametrize(
    "backend",
    ["mysql", "oracle", "invalid"],
)
def test_unsupported_environment_backend_is_rejected(
    monkeypatch,
    backend,
):
    """Invalid DB_BACKEND configuration is rejected explicitly."""

    monkeypatch.setattr(
        repository_factory,
        "connection",
        SimpleNamespace(vendor="postgresql"),
    )

    monkeypatch.setenv(
        "DB_BACKEND",
        backend,
    )

    with pytest.raises(
        EndoRegDBCompatibilityError,
        match="Unsupported DB_BACKEND",
    ):
        repository_factory.get_database_repository()


def test_backend_environment_variable_is_optional(
    monkeypatch,
):
    """Django remains authoritative when DB_BACKEND is unset."""

    monkeypatch.setattr(
        repository_factory,
        "connection",
        SimpleNamespace(vendor="postgresql"),
    )

    monkeypatch.delenv(
        "DB_BACKEND",
        raising=False,
    )

    repository = repository_factory.get_database_repository()

    assert isinstance(
        repository,
        DjangoORMRepository,
    ), "Repository factory incorrectly requires DB_BACKEND."
