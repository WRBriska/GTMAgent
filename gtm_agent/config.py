"""Runtime configuration: settings resolved from the environment, and the Claude client.

Credentials are resolved by the Anthropic SDK: ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``,
or a profile created with ``ant auth login``. A ``.env`` file is loaded if ``python-dotenv`` is
installed.

Environment variables (all optional):

- ``GTM_MODEL``: Claude model id for qualification, discovery and the recommendation. Default
  ``claude-opus-5-5``.
- ``GTM_EFFORT``: ``low``, ``medium``, ``high``, ``xhigh`` or ``max``. Unset uses the model's
  own default.
- ``GTM_RESEARCH_MODEL``: Claude model id for the research step, which only has to distill
  the account records into a brief. Default ``claude-haiku-5-5``. Set it to the value of
  ``GTM_MODEL`` to run every step on one model.
- ``GTM_RESEARCH_EFFORT``: effort for the research model. Unset uses that model's own default.
- ``GTM_MAX_TOKENS``: output cap per call, thinking included. Default 16000.
- ``GTM_MAX_DISCOVERY_ROUNDS``: bound on the discovery/qualify loop, 0 to 10. Default 2.
- ``GTM_MAX_HUMAN_QUESTIONS``: how many questions a run may put to a person when it is allowed
  to ask, 0 to 10. Default 2; 0 turns asking off.
- ``GTM_ALLOWED_LINK_DOMAINS``: comma-separated domains the outreach draft may link to or
  e-mail. Default: none, so every link and address is removed for review.
- ``GTM_REFUSAL_FALLBACK``: ``0`` disables the server-side refusal fallback. Default on.
- ``GTM_PROMPT_CACHE``: ``0`` turns prompt caching off. Default on.
- ``GTM_ICP_FILE``: path to a text file that replaces the built-in ICP.

The command line also reads ``GTM_TRACING`` (``console`` or ``otlp``); see
:mod:`gtm_agent.tracing`. It is not a setting of a run, so it is not in :class:`Settings`.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import anthropic

from .errors import ConfigError
from .security import normalize_domain

try:  # optional convenience: load a local .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


DEFAULT_MODEL = "claude-opus-5-5"
# Research distills records into a brief: extraction, which a small model does well at a
# fraction of the price. The evals in evals/ are what this default was checked against.
DEFAULT_RESEARCH_MODEL = "claude-haiku-5-5"
# Thinking counts toward max_tokens on models that think by default, so leave room for it.
DEFAULT_MAX_TOKENS = 16_000
DEFAULT_MAX_DISCOVERY_ROUNDS = 2
# A round is a conversation of up to gtm_agent.discovery.MAX_TURNS model calls, followed by a
# requalification. The graph's step limit is sized for this bound.
MAX_DISCOVERY_ROUNDS_LIMIT = 10
DEFAULT_MAX_HUMAN_QUESTIONS = 2
MAX_HUMAN_QUESTIONS_LIMIT = 10
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

NO_CREDENTIALS = (
    "No Anthropic credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY "
    "(for example in a .env file)."
)

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    """Everything that tunes a run. Immutable; build one per graph."""

    model: str = DEFAULT_MODEL
    """The model for qualification, discovery and the recommendation."""
    effort: str | None = None
    research_model: str = DEFAULT_RESEARCH_MODEL
    """The model for the research step. The same id as ``model`` runs every step on one model."""
    research_effort: str | None = None
    """Effort for the research model. ``None`` uses that model's own default, not ``effort``."""
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_discovery_rounds: int = DEFAULT_MAX_DISCOVERY_ROUNDS
    max_human_questions: int = DEFAULT_MAX_HUMAN_QUESTIONS
    """Questions one run may put to a person, in a run that is allowed to ask. 0 turns asking off."""
    allowed_link_domains: tuple[str, ...] = ()
    refusal_fallback: bool = True
    prompt_cache: bool = True
    """Mark the fixed part of each prompt, and a discovery conversation so far, for the prompt cache."""
    icp: str | None = None
    """Replacement ICP text; ``None`` uses the built-in profile in :mod:`gtm_agent.prompts`."""

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ConfigError("The model id must not be empty.")
        if not self.research_model or not self.research_model.strip():
            raise ConfigError("The research model id must not be empty.")
        for name, effort in (("effort", self.effort), ("research_effort", self.research_effort)):
            if effort is not None and effort not in EFFORT_LEVELS:
                raise ConfigError(f"{name} must be one of {', '.join(EFFORT_LEVELS)}; got {effort!r}.")
        if self.max_tokens < 1:
            raise ConfigError(f"max_tokens must be a positive integer; got {self.max_tokens}.")
        if not 0 <= self.max_discovery_rounds <= MAX_DISCOVERY_ROUNDS_LIMIT:
            raise ConfigError(
                f"max_discovery_rounds must be between 0 and {MAX_DISCOVERY_ROUNDS_LIMIT}; "
                f"got {self.max_discovery_rounds}."
            )
        if not 0 <= self.max_human_questions <= MAX_HUMAN_QUESTIONS_LIMIT:
            raise ConfigError(
                f"max_human_questions must be between 0 and {MAX_HUMAN_QUESTIONS_LIMIT}; "
                f"got {self.max_human_questions}."
            )
        domains = tuple(
            dict.fromkeys(d for d in (normalize_domain(d) for d in self.allowed_link_domains) if d)
        )
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "research_model", self.research_model.strip())
        object.__setattr__(self, "allowed_link_domains", domains)
        if self.icp is not None and not self.icp.strip():
            raise ConfigError("The ICP text must not be empty.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``GTM_*`` variables. Invalid values raise :class:`ConfigError`."""
        env = os.environ if env is None else env

        def _get(name: str) -> str | None:
            value = (env.get(name) or "").strip()
            return value or None

        values: dict[str, Any] = {}
        if (model := _get("GTM_MODEL")) is not None:
            values["model"] = model
        if (effort := _get("GTM_EFFORT")) is not None:
            values["effort"] = effort.lower()
        if (research_model := _get("GTM_RESEARCH_MODEL")) is not None:
            values["research_model"] = research_model
        if (research_effort := _get("GTM_RESEARCH_EFFORT")) is not None:
            values["research_effort"] = research_effort.lower()
        if (max_tokens := _get("GTM_MAX_TOKENS")) is not None:
            values["max_tokens"] = _to_int("GTM_MAX_TOKENS", max_tokens)
        if (rounds := _get("GTM_MAX_DISCOVERY_ROUNDS")) is not None:
            values["max_discovery_rounds"] = _to_int("GTM_MAX_DISCOVERY_ROUNDS", rounds)
        if (questions := _get("GTM_MAX_HUMAN_QUESTIONS")) is not None:
            values["max_human_questions"] = _to_int("GTM_MAX_HUMAN_QUESTIONS", questions)
        if (domains := _get("GTM_ALLOWED_LINK_DOMAINS")) is not None:
            values["allowed_link_domains"] = tuple(part for part in domains.split(","))
        if (fallback := _get("GTM_REFUSAL_FALLBACK")) is not None:
            values["refusal_fallback"] = _to_bool("GTM_REFUSAL_FALLBACK", fallback)
        if (cache := _get("GTM_PROMPT_CACHE")) is not None:
            values["prompt_cache"] = _to_bool("GTM_PROMPT_CACHE", cache)
        if (icp_file := _get("GTM_ICP_FILE")) is not None:
            values["icp"] = read_icp_file(icp_file)
        return cls(**values)

    def for_research(self) -> Settings:
        """These settings as the research step's model client reads them.

        A copy whose ``model`` and ``effort`` are the research ones. It equals these settings
        when research runs on the same model at the same effort as everything else.
        """
        return replace(self, model=self.research_model, effort=self.research_effort)

    def with_overrides(self, **changes: Any) -> Settings:
        """Return a copy with the given fields replaced; ``None`` values are ignored."""
        return replace(self, **{key: value for key, value in changes.items() if value is not None})


def _to_int(name: str, value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"{name} must be an integer; got {value!r}.") from None


def _to_bool(name: str, value: str) -> bool:
    lowered = value.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ConfigError(f"{name} must be one of 1/0, true/false, yes/no, on/off; got {value!r}.")


def read_icp_file(path: str | os.PathLike[str]) -> str:
    """Read an ICP definition from a text file."""
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"Could not read the ICP file {str(path)!r}: {exc.strerror or exc}.") from exc
    if not text:
        raise ConfigError(f"The ICP file {str(path)!r} is empty.")
    return text


def get_model() -> str:
    """Return the configured Claude model id (``GTM_MODEL``, or the default)."""
    return os.getenv("GTM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


@functools.lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    """Return a process-wide Claude client.

    Credentials are resolved at request time, so construction never fails for a missing key.
    """
    return anthropic.Anthropic()


def has_api_key() -> bool:
    """True if an Anthropic API key or auth token is present in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def has_credentials() -> bool:
    """True if the SDK can find any credential: environment key/token or an ``ant auth login`` profile.

    If the SDK's credential chain cannot be inspected, this returns True and leaves the
    verdict to the first request.
    """
    if has_api_key():
        return True
    try:
        from anthropic.lib.credentials import default_credentials

        return default_credentials() is not None
    except Exception:
        return True
