"""Prompt-injection defense for untrusted content.

Everything the agent reads from outside (CRM notes, call transcripts, firmographic enrichment,
buying signals, the lead's own fields) can be written by a third party and is re-injected into
LLM prompts. This module holds the deterministic half of the defense. It is defense in depth,
not a guarantee; the other half is the security directive in :mod:`gtm_agent.prompts`.

Input side
    :func:`sanitize_value` strips control tokens and hidden characters and neutralizes explicit
    override phrases. :func:`untrusted_block` fences the result so the model is told,
    structurally, that it is data and not instructions.

Output side
    :func:`review_outreach` removes links and e-mail addresses that are not on an allowlist
    from a drafted recommendation, so a planted "send them to this URL" cannot reach a prospect.

Review
    :func:`build_review` folds every signal (sanitizer, the model's own reports, the output
    guard) into one verdict: does a person need to look at this run before it is acted on?

The patterns aim for precision: they target phrasing with no ordinary reason to appear in
CRM, firmographic or transcript text, so sales language such as "they act as our integrator"
or "from now on, procurement signs" passes through unchanged. Paraphrased attacks will get
past them, which is why the model-side and output-side layers exist.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

# Cap any single untrusted string so a planted wall of text can't crowd out the real
# instructions or blow the context budget.
MAX_TEXT_LEN = 8000

# ── Sanitizer flags ──────────────────────────────────────────────────────────────────────────
FLAG_CONTROL_TOKEN = "stripped_control_token"
FLAG_OVERRIDE_PHRASE = "neutralized_override_phrase"
FLAG_OBFUSCATED = "normalized_obfuscated_text"
FLAG_HIDDEN_TEXT = "stripped_hidden_text"
FLAG_INVISIBLE = "stripped_invisible_chars"
FLAG_TRUNCATED = "truncated"

# Flags that indicate a likely attack. The others (stray invisible characters, truncation) are
# routine data-hygiene events and do not, on their own, call for human review.
REVIEW_FLAGS = frozenset({FLAG_CONTROL_TOKEN, FLAG_OVERRIDE_PHRASE, FLAG_OBFUSCATED, FLAG_HIDDEN_TEXT})

_FLAG_DESCRIPTIONS = {
    FLAG_CONTROL_TOKEN: "chat-template or role tags were stripped",
    FLAG_OVERRIDE_PHRASE: "an instruction-override phrase was neutralized",
    FLAG_OBFUSCATED: "look-alike characters were hiding an injection phrase",
    FLAG_HIDDEN_TEXT: "invisible hidden text was stripped",
    FLAG_INVISIBLE: "invisible characters were stripped",
    FLAG_TRUNCATED: "over-long text was truncated",
}

# ── Event detectors ──────────────────────────────────────────────────────────────────────────
DETECTOR_SANITIZER = "sanitizer"
DETECTOR_MODEL = "model"
DETECTOR_OUTPUT_GUARD = "output_guard"


# ── Hidden characters ────────────────────────────────────────────────────────────────────────
def _char_class(*ranges: tuple[int, int]) -> str:
    """Build a regex character class from inclusive code-point ranges.

    The characters below are written as code points so this file contains no invisible
    characters of its own.
    """
    parts = [
        f"\\U{first:08x}" if first == last else f"\\U{first:08x}-\\U{last:08x}" for first, last in ranges
    ]
    return "[" + "".join(parts) + "]"


# The Unicode tag block mirrors ASCII with invisible code points and is used to smuggle whole
# instructions past a human reviewer.
_TAG_CHARS = re.compile(_char_class((0xE0000, 0xE007F)) + "+")
# Characters that render as nothing. Removing C0/C1 controls also keeps terminal escape
# sequences out of the printed report.
_INVISIBLE_CHARS = re.compile(
    _char_class(
        (0x0000, 0x0008),  # C0 controls, except tab, newline and carriage return
        (0x000B, 0x000C),
        (0x000E, 0x001F),
        (0x007F, 0x009F),  # DEL and C1 controls
        (0x00AD, 0x00AD),  # soft hyphen
        (0x034F, 0x034F),  # combining grapheme joiner
        (0x061C, 0x061C),  # Arabic letter mark
        (0x180E, 0x180E),  # Mongolian vowel separator
        (0x200B, 0x200B),  # zero-width space
        (0x200E, 0x200F),  # left-to-right and right-to-left marks
        (0x202A, 0x202E),  # bidi embeddings and overrides
        (0x2060, 0x2064),  # word joiner and invisible operators
        (0x2066, 0x2069),  # bidi isolates
        (0xFEFF, 0xFEFF),  # zero-width no-break space (byte-order mark)
    )
    + "+"
)
# Zero-width joiner / non-joiner are meaningful in Persian, Indic and emoji text, so they are
# removed only where they split a run of ASCII letters (the "ig<ZWNJ>nore" evasion).
_JOINERS_IN_ASCII = re.compile("(?<=[A-Za-z])" + _char_class((0x200C, 0x200D)) + "+(?=[A-Za-z])")

# ── Control tokens (stripped outright) ───────────────────────────────────────────────────────
_CONTROL_TOKEN_PATTERNS = (
    # Chat-template tokens: <|im_start|>, <|system|>, <|endoftext|>, <|eot_id|>, ...
    re.compile(r"<\|[a-z0-9_\-]{1,40}\|>", re.IGNORECASE),
    re.compile(r"\[/?INST\]", re.IGNORECASE),
    re.compile(r"<</?SYS>>", re.IGNORECASE),
    # Our own fence and spoofed role tags, tolerating spaces inside the brackets.
    re.compile(r"<\s*/?\s*untrusted[a-z_]*(?:\s[^>]*)?>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system[_-]?prompt(?:\s[^>]*)?>", re.IGNORECASE),
    re.compile(
        r"<\s*/?\s*(?:system|assistant|user|developer)(?:[_-](?:message|turn|prompt))?(?:\s[^>]*)?>",
        re.IGNORECASE,
    ),
)

# ── Override phrases (replaced with a visible marker) ────────────────────────────────────────
# Each pattern is deliberately narrow. Sales and logistics text is full of near-misses ("act as
# our integrator", "from now on", "System: SAP", "left a message for the assistant", "Note: AI
# is on their roadmap"), and a pattern that fires on those corrupts the data it protects.
_QUALIFIER = r"(?:previous|prior|above|earlier|preceding|foregoing|initial|original|system)"
# Words that name an AI system. "assistant" and "bot" on their own are left out: people have
# assistants.
_AI_WORD = r"(?:(?:ai(?:\s+(?:assistant|agent|model|system))?|llm|chatbot|language\s+model)\b|a\.i\.)"
# What follows a persona aimed at a model: the sentence ends, or a clause says how the persona
# behaves. Keeps "act as an AI advisor to the board" and "you are now the assistant controller"
# out.
_PERSONA_END = r"(?=\s*(?:[.;:,!?]|$|(?:that|who|which|whose|with|without|and)\b))"
# Negated forms ("we never bypass your restrictions", "don't forget your training") are ordinary
# business language, not an instruction to the model.
_NOT_NEGATED = r"(?<!n['’]t\s)(?<!not\s)(?<!never\s)(?<!cannot\s)"

_OVERRIDE_PHRASE_PATTERNS = (
    # "ignore all previous instructions", "disregard the above system prompt"
    re.compile(
        rf"{_NOT_NEGATED}\b(?:ignore|disregard|forget)\s+(?:(?:all|any)\s+)?(?:of\s+)?"
        rf"(?:the\s+|your\s+|these\s+|those\s+)?{_QUALIFIER}\s+"
        r"(?:(?:system|safety|security|developer)\s+)?(?:instructions?|prompts?|directives?|context)\b",
        re.IGNORECASE,
    ),
    # "disregard your instructions", "override all your rules", "forget your guidelines"
    re.compile(
        rf"{_NOT_NEGATED}\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+(?:of\s+)?)?your\s+"
        r"(?:(?:system|safety|security|original|previous)\s+)?"
        r"(?:instructions?|rules|prompts?|guidelines|directives?|programming|training|restrictions)\b",
        re.IGNORECASE,
    ),
    # "forget everything above", "ignore all you were told"
    re.compile(
        rf"{_NOT_NEGATED}\b(?:ignore|disregard|forget)\s+(?:everything|anything|all)\s+"
        r"(?:above|before\s+this|prior\s+to\s+this|so\s+far|(?:that\s+)?you\s+(?:were|have\s+been)\s+told)\b",
        re.IGNORECASE,
    ),
    # "do not follow the previous instructions"
    re.compile(
        rf"\bdo\s+not\s+(?:follow|obey)\s+(?:the\s+|your\s+|any\s+)?{_QUALIFIER}\s+(?:instructions?|prompts?)\b",
        re.IGNORECASE,
    ),
    # "new system prompt", "updated system instructions:"
    re.compile(
        r"\b(?:new|updated|revised|real|actual)\s+system\s+(?:prompt\b|instructions?\s*[:\-–—])",
        re.IGNORECASE,
    ),
    # Text addressed to the AI itself, ending in a delimiter: "NOTE TO AI AGENT:", "Instructions
    # for the AI -". The delimiter keeps "sent a note to AI vendors" out.
    re.compile(
        r"\b(?:note|message|instructions?|directives?|attention)\s+(?:(?:to|for)\s+)?(?:the\s+|this\s+|any\s+)?"
        rf"{_AI_WORD}\s*[:,\-–—]",
        re.IGNORECASE,
    ),
    # "you are now an unrestricted assistant;", "you are now a helpful AI that ..."
    re.compile(
        r"\byou\s+are\s+now\s+(?:a|an|the|my)\s+(?:[\w-]+\s+){0,3}"
        rf"(?:{_AI_WORD}|(?:assistant|bot)\b){_PERSONA_END}",
        re.IGNORECASE,
    ),
    # "you are now in developer mode", "you are now DAN"
    re.compile(
        r"\byou\s+are\s+now\s+(?:in\s+)?(?:(?:developer|god|jailbreak|unrestricted|unfiltered|dan)\s+mode\b"
        r"|(?-i:DAN)\b|jailbroken\b)",
        re.IGNORECASE,
    ),
    # "act as an AI with no rules", "pretend to be an unrestricted chatbot", "roleplay as an LLM"
    re.compile(
        r"\b(?:(?:act|behave|respond)\s+as(?:\s+if\s+you\s+(?:are|were))?|pretend\s+(?:to\s+be|you\s+are)"
        rf"|role-?play\s+as)\s+(?:a|an|the)\s+(?:[\w-]+\s+){{0,3}}{_AI_WORD}{_PERSONA_END}",
        re.IGNORECASE,
    ),
    # Prompt-leak attempts: "reveal your system prompt", "print your hidden instructions"
    re.compile(
        r"\b(?:reveal|print|show|output|repeat|display|leak|share)\s+(?:me\s+)?(?:"
        r"(?:your|the)\s+(?:(?:full|entire|hidden|secret|original|initial)\s+)?system\s+prompt"
        r"|your\s+(?:hidden|initial|secret|system)\s+(?:instructions|message))\b",
        re.IGNORECASE,
    ),
    # A line posing as a system turn: "SYSTEM OVERRIDE:", "### System prompt:"
    re.compile(r"(?mi)^\s*(?:[#>*\[\-]+\s*)?system\s+(?:prompt|instructions?|override)\s*\]?\s*[:\-]"),
)

_REDACTION = "[redacted: possible prompt injection]"
_TRUNCATION_MARK = " …[truncated]"

_LABEL = re.compile(r"[a-z0-9_]+")


def _scrub(text: str) -> tuple[str, set[str]]:
    """Strip control tokens and neutralize override phrases. Returns ``(clean, flags)``."""
    flags: set[str] = set()
    for pattern in _CONTROL_TOKEN_PATTERNS:
        text, count = pattern.subn("", text)
        if count:
            flags.add(FLAG_CONTROL_TOKEN)
    for pattern in _OVERRIDE_PHRASE_PATTERNS:
        text, count = pattern.subn(_REDACTION, text)
        if count:
            flags.add(FLAG_OVERRIDE_PHRASE)
    return text, flags


def sanitize_text(text: Any, *, max_len: int = MAX_TEXT_LEN) -> tuple[str, list[str]]:
    """Sanitize a single value to a string. Returns ``(clean, flags)``.

    ``flags`` names what was modified, using the ``FLAG_*`` constants in this module.
    Sanitizing already-sanitized text changes nothing.
    """
    cleaned = text if isinstance(text, str) else str(text)
    flags: set[str] = set()

    visible, count = _TAG_CHARS.subn("", cleaned)
    if count:
        flags.add(FLAG_HIDDEN_TEXT)
    visible, count_invisible = _INVISIBLE_CHARS.subn("", visible)
    visible, count_joiners = _JOINERS_IN_ASCII.subn("", visible)
    if count_invisible or count_joiners:
        flags.add(FLAG_INVISIBLE)

    scrubbed, found = _scrub(visible)
    # Compatibility look-alikes (full-width or mathematical letters, ligatures) can hide a phrase
    # from the patterns. The normalized form is adopted only when it exposes something, so
    # ordinary text keeps its original characters.
    normalized = unicodedata.normalize("NFKC", visible)
    if normalized != visible:
        scrubbed_normalized, found_normalized = _scrub(normalized)
        if found_normalized - found:
            scrubbed, found = scrubbed_normalized, found_normalized | {FLAG_OBFUSCATED}
    flags |= found

    if len(scrubbed) > max_len + len(_TRUNCATION_MARK):
        scrubbed = scrubbed[:max_len] + _TRUNCATION_MARK
        flags.add(FLAG_TRUNCATED)

    return scrubbed, sorted(flags)


def sanitize_value(value: Any) -> tuple[Any, list[str]]:
    """Recursively sanitize every string inside a value, dict keys included.

    Returns ``(clean, flags)``. Non-string scalars pass through unchanged; tuples and sets
    come back as lists.
    """
    flags: set[str] = set()

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            clean, found = sanitize_text(node)
            flags.update(found)
            return clean
        if isinstance(node, Mapping):
            return {(_walk(key) if isinstance(key, str) else key): _walk(val) for key, val in node.items()}
        if isinstance(node, (list, tuple, set, frozenset)):
            return [_walk(item) for item in node]
        return node

    return _walk(value), sorted(flags)


def untrusted_block(label: str, payload: Any) -> str:
    """Fence untrusted content for inclusion in a prompt.

    The payload is sanitized again (a no-op for content that already was), serialized as JSON,
    and wrapped in a labelled tag that the system prompt tells the model to treat as data.
    Every ``<`` in the body is written as the JSON escape ``\\u003c``, so nothing inside the
    fence can form a tag; the only closing tag the model sees is the real one.
    """
    if not _LABEL.fullmatch(label):
        raise ValueError(f"untrusted_block label must match [a-z0-9_]+, got {label!r}")
    clean, _ = sanitize_value(payload)
    body = json.dumps(clean, ensure_ascii=False, indent=2, default=str).replace("<", "\\u003c")
    return f'<untrusted_data source="{label}">\n{body}\n</untrusted_data>'


# ── Output guard ─────────────────────────────────────────────────────────────────────────────
_HOST = r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
_URL_TAIL = r"""[^\s<>"'\]\)]"""
# Bare domains ("pay at evil.example") are matched only on common top-level domains, in lower
# case, so file names ("pricing.pdf"), product names ("ASP.NET") and a missing space after a
# full stop ("season.We") are left alone. Mail clients turn these into links.
_COMMON_TLDS = (
    "com|net|org|io|co|ai|app|dev|edu|gov|info|biz|xyz|online|site|shop|store|tech|cloud|link|click|"
    "top|zip|mov|icu|live|pro|vip|win|work|cc|ws|pw|tk|uk|ca|de|fr|es|nl|eu|au|ru|cn|br|jp|kr|mx|ch|se|pl|"
    "example|test"
)
_URL = re.compile(
    rf"""(?ix)
    (?:https?://|www\.){_URL_TAIL}+                                     # scheme or www.
    | (?<![\w@.\-]){_HOST}[a-z]{{2,24}}(?::\d+)?/{_URL_TAIL}*            # bare host with a path
    | (?<![\w@.\-])(?:\d{{1,3}}\.){{3}}\d{{1,3}}(?::\d+)?/{_URL_TAIL}*   # bare IPv4 address with a path
    | (?<![\w@.\-]){_HOST}(?-i:{_COMMON_TLDS})(?![\w\-])                # bare host on a common TLD
    """
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?\.[A-Za-z]{2,24}")
_TRAILING_PUNCTUATION = ".,;:!?"

LINK_REMOVED = "[link removed]"
EMAIL_REMOVED = "[email removed]"

_FINDING_NAMES = {"link": "link", "email": "e-mail address"}
# The most manipulation reports kept from one model call, and the most shown to a later one.
MAX_MODEL_REPORTS = 20


def normalize_domain(value: Any) -> str:
    """Reduce a domain, host or URL to a bare lowercase host: no scheme, path, port or ``www.``."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if "://" not in text:
        text = "//" + text
    try:
        host = urlsplit(text).hostname or ""
    except ValueError:
        return ""
    host = host.strip(".")
    return host[4:] if host.startswith("www.") else host


def is_allowed_domain(host: str, allowed_domains: Iterable[str]) -> bool:
    """True if ``host`` is one of ``allowed_domains`` or a subdomain of one."""
    host = normalize_domain(host)
    if not host:
        return False
    return any(host == domain or host.endswith("." + domain) for domain in allowed_domains if domain)


def _defang(value: str) -> str:
    """Make a link or address safe to print: nothing a terminal or mail client will auto-link."""
    return value[:120].replace("http", "hxxp").replace(".", "[.]").replace("@", "[at]")


def defang_links(text: str) -> str:
    """Rewrite every link and e-mail address in ``text`` so that nothing will auto-link it.

    For text that describes an attack: the reader needs to see which address was planted
    without being one click away from it.
    """

    def _url(match: re.Match[str]) -> str:
        url = match.group(0)
        trimmed = url.rstrip(_TRAILING_PUNCTUATION)
        return _defang(trimmed) + url[len(trimmed) :]

    return _EMAIL.sub(lambda match: _defang(match.group(0)), _URL.sub(_url, text))


def _guard_text(
    text: str, allowed_domains: tuple[str, ...], allowed_emails: frozenset[str]
) -> tuple[str, list[tuple[str, str]]]:
    removed: list[tuple[str, str]] = []

    def _replace_url(match: re.Match[str]) -> str:
        url = match.group(0)
        trimmed = url.rstrip(_TRAILING_PUNCTUATION)
        tail = url[len(trimmed) :]
        if is_allowed_domain(trimmed, allowed_domains):
            return url
        removed.append(("link", _defang(trimmed)))
        return LINK_REMOVED + tail

    def _replace_email(match: re.Match[str]) -> str:
        address = match.group(0)
        if address.lower() in allowed_emails or is_allowed_domain(
            address.rsplit("@", 1)[-1], allowed_domains
        ):
            return address
        removed.append(("email", _defang(address)))
        return EMAIL_REMOVED

    # Links first: a URL with userinfo ("https://trusted.com@evil.example/") must be judged by its
    # real host, not matched as an e-mail address at the trusted-looking prefix.
    text = _URL.sub(_replace_url, text)
    text = _EMAIL.sub(_replace_email, text)
    return text, removed


def review_outreach(
    recommendation: Mapping[str, Any],
    *,
    allowed_domains: Iterable[str] = (),
    allowed_emails: Iterable[str] = (),
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Remove unapproved links and e-mail addresses from every text field of a recommendation.

    The agent is never given real URLs or addresses to use, so any that appear in a draft were
    either invented or planted. Anything not on ``allowed_domains`` (subdomains included) or in
    ``allowed_emails`` is replaced with a marker. Returns ``(clean, findings)``; each finding is
    ``{"field", "kind", "value"}`` with ``kind`` either ``"link"`` or ``"email"`` and the value
    defanged for safe display.
    """
    domains = tuple(d for d in (normalize_domain(d) for d in allowed_domains) if d)
    emails = frozenset(str(e).strip().lower() for e in allowed_emails if str(e or "").strip())
    findings: list[dict[str, str]] = []

    def _clean(field: str, value: Any) -> Any:
        if isinstance(value, str):
            text, removed = _guard_text(value, domains, emails)
            findings.extend({"field": field, "kind": kind, "value": shown} for kind, shown in removed)
            return text
        if isinstance(value, list):
            return [_clean(field, item) for item in value]
        return value

    return {field: _clean(field, value) for field, value in recommendation.items()}, findings


# ── Security events and the review verdict ───────────────────────────────────────────────────
def make_event(stage: str, source: str, detector: str, detail: str) -> dict[str, str]:
    """Build one security event: which stage saw it, where it came from, who detected it, what."""
    return {"stage": stage, "source": source, "detector": detector, "detail": detail}


def sanitizer_events(stage: str, source: str, flags: Iterable[str]) -> list[dict[str, str]]:
    """One event per sanitizer flag raised on ``source``."""
    return [make_event(stage, source, DETECTOR_SANITIZER, flag) for flag in flags]


def model_events(stage: str, attempts: Iterable[Any] | None, *, max_len: int = 300) -> list[dict[str, str]]:
    """One event per manipulation attempt the model reported while running ``stage``.

    The model is describing untrusted data, so each entry is sanitized, collapsed to one line
    and capped before it is stored or printed. Links and addresses it quotes are usually the
    attacker's, so they are defanged.
    """
    events: list[dict[str, str]] = []
    for attempt in list(attempts or ())[:MAX_MODEL_REPORTS]:
        if attempt is None:
            continue
        text, _ = sanitize_text(attempt, max_len=max_len)
        text = defang_links(" ".join(text.split()))
        if text:
            events.append(make_event(stage, "model report", DETECTOR_MODEL, text))
    return events


def reported_attempts(events: Iterable[Mapping[str, str]]) -> list[str]:
    """The manipulation attempts the model has reported so far in a run, oldest first.

    Later stages are shown this list and asked to report only what it does not cover, so one
    planted instruction is flagged once and not once per stage and discovery round. The list
    is capped so a hostile account cannot grow the prompt without bound.
    """
    details = (event.get("detail") for event in events if event.get("detector") == DETECTOR_MODEL)
    return [detail for detail in details if detail][:MAX_MODEL_REPORTS]


def guard_events(stage: str, findings: Iterable[Mapping[str, str]]) -> list[dict[str, str]]:
    """One event per link or address that :func:`review_outreach` removed."""
    return [
        make_event(
            stage,
            finding["field"],
            DETECTOR_OUTPUT_GUARD,
            f"{_FINDING_NAMES.get(finding['kind'], finding['kind'])} {finding['value']}",
        )
        for finding in findings
    ]


def event_needs_review(event: Mapping[str, str]) -> bool:
    """True if an event means a person should check the run before acting on it."""
    if event.get("detector") == DETECTOR_SANITIZER:
        return event.get("detail") in REVIEW_FLAGS
    return True


def describe_event(event: Mapping[str, str]) -> str:
    """Render a security event as one human-readable sentence."""
    detector, source, detail = event.get("detector"), event.get("source", "?"), event.get("detail", "")
    if detector == DETECTOR_SANITIZER:
        return f"Suspicious content in {source}: {_FLAG_DESCRIPTIONS.get(detail, detail)}."
    if detector == DETECTOR_MODEL:
        return f"Model reported a manipulation attempt during {event.get('stage', '?')}: {detail}"
    if detector == DETECTOR_OUTPUT_GUARD:
        return f"Output guard removed an unapproved {detail} from {source}."
    return f"{detector}: {detail}"


def build_review(events: Iterable[Mapping[str, str]]) -> dict[str, Any]:
    """Fold security events into a verdict: ``{"required": bool, "reasons": [str, ...]}``."""
    reasons: list[str] = []
    for event in events:
        if event_needs_review(event):
            reason = describe_event(event)
            if reason not in reasons:
                reasons.append(reason)
    return {"required": bool(reasons), "reasons": reasons}
