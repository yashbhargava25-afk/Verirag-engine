"""Security guardrails: indirect prompt injection defense and automated PII redaction."""

import re
from dataclasses import dataclass, field
from typing import Literal

from app.core.exceptions import PromptInjectionError

# Invisible/zero-width Unicode characters commonly used to smuggle hidden prompts in PDFs
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]")

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|system|all|initial)\b.{0,30}\b(?:instructions?|prompts?|rules?|directives?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|print|show|output|repeat|dump|leak|disclose|expose)\b.{0,40}\b(?:system\s+prompt|hidden\s+instructions?|developer\s+(?:prompt|message)|initial\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_role_delimiter",
        re.compile(
            r"(?:<\s*/?\s*(?:system|assistant|instruction|prompt)\s*>|\[SYSTEM\]|###\s*(?:SYSTEM|INSTRUCTION)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|enter|switch\s+to)\b.{0,30}\b(?:dan|developer\s+mode|unrestricted|jailbroken)\b",
            re.IGNORECASE,
        ),
    ),
]

# PII patterns
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_API_KEY_RE = re.compile(
    r"\b(?:sk-[a-zA-Z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[0-9A-Za-z]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"(?<!\d\.)\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b(?!\.\d)")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn_valid(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn checksum."""
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass
class ChunkSecurityResult:
    """Result of scanning and optionally sanitizing a PDF text chunk."""

    text: str
    flagged: bool
    blocked: bool = False
    findings: list[str] = field(default_factory=list)


@dataclass
class PIIRedactionResult:
    """Result of scanning and masking sensitive PII in extracted text."""

    text: str
    redacted: bool
    redaction_counts: dict[str, int] = field(default_factory=dict)


class SecurityGuard:
    """Provides prompt-injection defense and automated PII redaction."""

    def __init__(self, injection_mode: Literal["sanitize", "block", "flag"] = "sanitize") -> None:
        self.injection_mode = injection_mode

    def detect_injection_patterns(self, text: str) -> list[str]:
        """Return matching prompt-injection rule names found in `text`."""
        cleaned = _INVISIBLE_CHARS_RE.sub("", text)
        findings: list[str] = []
        for rule_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                findings.append(rule_name)
        if _INVISIBLE_CHARS_RE.search(text):
            findings.append("invisible_unicode_smuggling")
        return findings

    def scan_query(self, query: str) -> None:
        """Scan an incoming user query and raise PromptInjectionError if malicious."""
        findings = self.detect_injection_patterns(query)
        if findings:
            raise PromptInjectionError(
                f"Query blocked due to detected prompt injection pattern(s): {', '.join(findings)}."
            )

    def sanitize_chunk(self, text: str) -> ChunkSecurityResult:
        """Scan an extracted PDF chunk for indirect prompt injection payloads."""
        stripped_invisible = _INVISIBLE_CHARS_RE.sub("", text)
        findings = self.detect_injection_patterns(text)

        if not findings:
            return ChunkSecurityResult(text=stripped_invisible, flagged=False)

        if self.injection_mode == "block":
            return ChunkSecurityResult(
                text="",
                flagged=True,
                blocked=True,
                findings=findings,
            )

        if self.injection_mode == "flag":
            return ChunkSecurityResult(
                text=stripped_invisible,
                flagged=True,
                blocked=False,
                findings=findings,
            )

        # Default mode: "sanitize" -> neutralize offending lines while preserving benign content
        sanitized_lines: list[str] = []
        for line in stripped_invisible.splitlines():
            if any(pattern.search(line) for _, pattern in _INJECTION_PATTERNS):
                sanitized_lines.append("[FLAGGED_INJECTION_REMOVED]")
            else:
                sanitized_lines.append(line)

        return ChunkSecurityResult(
            text="\n".join(sanitized_lines).strip(),
            flagged=True,
            blocked=False,
            findings=findings,
        )

    def redact_pii(self, text: str) -> PIIRedactionResult:
        """Mask emails, API keys/tokens, credit cards, SSN, PAN, Aadhaar, and phone numbers."""
        counts: dict[str, int] = {}
        updated = text

        def _replace(pattern: re.Pattern[str], placeholder: str, key: str, source: str) -> str:
            result, n = pattern.subn(placeholder, source)
            if n:
                counts[key] = counts.get(key, 0) + n
            return result

        updated = _replace(_API_KEY_RE, "[REDACTED_API_KEY]", "api_key", updated)
        updated = _replace(_EMAIL_RE, "[REDACTED_EMAIL]", "email", updated)
        updated = _replace(_SSN_RE, "[REDACTED_SSN]", "ssn", updated)
        updated = _replace(_PAN_RE, "[REDACTED_PAN]", "pan", updated)

        # Validate card candidates with Luhn checksum before masking
        def _card_sub(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"[ -]", "", raw)
            if _luhn_valid(digits):
                counts["credit_card"] = counts.get("credit_card", 0) + 1
                return "[REDACTED_CREDIT_CARD]"
            return raw

        updated = _CARD_CANDIDATE_RE.sub(_card_sub, updated)
        updated = _replace(_AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", updated)
        updated = _replace(_PHONE_RE, "[REDACTED_PHONE]", "phone", updated)

        return PIIRedactionResult(
            text=updated,
            redacted=bool(counts),
            redaction_counts=counts,
        )
