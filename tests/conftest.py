"""Shared fixtures. Every test runs offline and independently of the developer's environment."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest

from gtm_agent import Settings, build_graph, config
from tests.fakes import FakeLLM


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No real client, and no ``GTM_*`` settings leaking in from the shell or a local ``.env``."""
    for name in list(os.environ):
        if name.startswith("GTM_"):
            monkeypatch.delenv(name)

    def _no_client() -> Any:
        raise AssertionError("A test tried to create a real Anthropic client.")

    monkeypatch.setattr(config, "get_client", _no_client)


@pytest.fixture
def make_graph() -> Callable[..., Any]:
    """Build a graph on a ``FakeLLM``. Keyword arguments other than ``llm``/``provider`` are settings."""

    def _make(llm: Any = None, provider: Any = None, **settings: Any) -> Any:
        return build_graph(
            settings=Settings(**settings),
            provider=provider,
            llm=llm if llm is not None else FakeLLM(),
        )

    return _make
