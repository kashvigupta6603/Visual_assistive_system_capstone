"""
Public API contract tests.

These tests ensure that external modules such as the future
central engine can depend only on the documented package interface.
"""

from __future__ import annotations

import context_understanding as cu


EXPECTED_PUBLIC_API = {
    "ContextSettings",
    "DEFAULT_CONTEXT_SETTINGS",
    "ContextProcessingResult",
    "ContextUnderstandingService",
    "create_context_service",
    "create_session",
    "restore_session",
}


def test_declared_public_api_is_stable() -> None:
    """Verify every documented symbol is exported."""

    assert set(cu.__all__) == (
        EXPECTED_PUBLIC_API
    )


def test_public_symbols_are_importable() -> None:
    """Verify every public symbol is actually available."""

    for name in EXPECTED_PUBLIC_API:
        assert hasattr(cu, name)


def test_service_is_constructible() -> None:
    """Verify the primary service can be created."""

    service = cu.create_session()

    assert isinstance(
        service,
        cu.ContextUnderstandingService,
    )


def test_default_settings_are_available() -> None:
    """Verify default configuration is exposed."""

    assert isinstance(
        cu.DEFAULT_CONTEXT_SETTINGS,
        cu.ContextSettings,
    )


def test_processing_result_is_available() -> None:
    """Verify the main result contract is exposed."""

    assert (
        cu.ContextProcessingResult
        is not None
    )


def test_factory_aliases_are_available() -> None:
    """Verify supported service factories."""

    assert callable(
        cu.create_context_service
    )

    assert callable(
        cu.create_session
    )

    assert callable(
        cu.restore_session
    )