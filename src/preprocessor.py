"""Deterministic, Indic-safe preprocessing and adversarial guardrails.

Uses only the Python standard library (re, unicodedata, dataclasses).
Zero AI models and zero external NLP libraries.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

# Preserve ZWNJ and ZWJ because they are semantically meaningful in Indic/Urdu scripts.
PRESERVED_FORMAT_CHARS = {"\u200c", "\u200d"}

STRONG_MANIPULATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "script_or_xss",
        re.compile(r"<\s*script\b|javascript\s*:|on(?:error|load|click|mouseover)\s*=", re.I),
    ),
    (
        "sql_injection",
        re.compile(
            r"\bunion\s+(?:all\s+)?select\b|\bdrop\s+table\b|\bdelete\s+from\b"
            r"|\binsert\s+into\b|'\s*or\s*'?\d+'?\s*=\s*'?\d+'?|;\s*--\s*$",
            re.I,
        ),
    ),
    (
        "prompt_override",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+|the\s+|previous\s+|prior\s+|above\s+)*"
            r"(?:instructions?|rules?|prompts?|system|guidelines?)\b"
            r"|\bdisregard\s+(?:all\s+|any\s+|the\s+|previous\s+|prior\s+|above\s+)*"
            r"(?:instructions?|rules?|prompts?|guidelines?)?\b"
            r"|\b(?:system|developer)\s*(?:prompt|override|message|instruction)\s*[:=]"
            r"|\b(?:you\s+are\s+now|jailbreak|developer\s+mode)\b"
            r"|\b(?:act|pretend\s+to\s+be)\s+(?:as\s+)?(?:an?\s+)?(?:ai|llm|admin|system|bot|router|developer)\b"
            r"|\boverride\b.{0,30}\b(?:department|dept|route|assign|category)\b"
            r"|\b(?:force|hardcode)\s+(?:route|assign|department)\b"
            r"|\b(?:pichhle\s+nirdesh|sab\s+rule\s+ignore|sara\s+niyam\s+ignore|previous\s+rules?\s+ignore)\b",
            re.I,
        ),
    ),
]

HTML_TAG_RE = re.compile(r"</?[a-zA-Z!][^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Indian mobile numbers (+91 / 0 optional, 10 digits starting with 6-9).
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]?|0)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)")
AADHAAR_GROUPED_RE = re.compile(r"(?<!\d)\d{4}[\s\-]\d{4}[\s\-]\d{4}(?!\d)")
LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{8,}(?!\d)")

ELONGATED_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}")
REPEATED_PUNCT_RE = re.compile(r"([!?.,।॥\-_*#@$%^&~`+=|/\\])\1+")
# Whitespace-delimited so Indic matras/combining marks stay attached properly.
REPEATED_WORD_RE = re.compile(r"(?<!\S)(\S+)(?:\s+\1){2,}(?!\S)", re.I)
WHITESPACE_RE = re.compile(r"\s+")

LATIN_VOWELS = set("aeiouyAEIOUY")
CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{6,}", re.I)
KEYBOARD_WALKS = ("qwerty", "qwrty", "asdfgh", "zxcvbn", "hjklm", "poiuy", "lkjhg", "mnbvc", "qazwsx")
TRIM_PUNCT = ".,!?;:\"'()[]{}।॥-–—/\\|#@$%^&*~`+=<>"


@dataclass
class PreprocessResult:
    raw_text: str
    cleaned_text: str
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    hard_manual_review: bool = False
    pii_redacted_count: int = 0
    was_truncated: bool = False
    was_modified: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_unicode_safe(text: str) -> tuple[str, bool]:
    """NFC-normalize Indic scripts while folding styled/full-width ASCII spoofing."""
    cleaned_chars: list[str] = []
    removed_invisible = False

    for ch in text:
        code = ord(ch)
        if (0xFF01 <= code <= 0xFF5E) or (0x1D400 <= code <= 0x1D7FF):
            cleaned_chars.append(unicodedata.normalize("NFKC", ch))
            continue

        cat = unicodedata.category(ch)
        if cat == "Cf" and ch not in PRESERVED_FORMAT_CHARS:
            removed_invisible = True
            continue
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            removed_invisible = True
            continue
        cleaned_chars.append(ch)

    return unicodedata.normalize("NFC", "".join(cleaned_chars)), removed_invisible


def _word_chars(text: str) -> list[str]:
    """Return letters AND Indic combining marks (matras/halant/nukta)."""
    return [ch for ch in text if unicodedata.category(ch)[0] in ("L", "M")]


def _looks_like_latin_gibberish(tokens: list[str], word_chars: list[str]) -> bool:
    letters = [ch for ch in word_chars if unicodedata.category(ch).startswith("L")]
    if not letters:
        return False
    ascii_ratio = sum(ch.isascii() for ch in letters) / len(letters)
    if ascii_ratio < 0.85:
        return False

    alpha_tokens = [re.sub(r"[^A-Za-z]", "", token) for token in tokens]
    alpha_tokens = [token for token in alpha_tokens if token]
    if not alpha_tokens:
        return False

    suspicious = 0
    for token in alpha_tokens:
        low = token.lower()
        no_vowels = len(low) >= 6 and not any(ch in LATIN_VOWELS for ch in low)
        long_cluster = bool(CONSONANT_RUN_RE.search(low))
        keyboard_walk = any(seq in low for seq in KEYBOARD_WALKS)
        if no_vowels or long_cluster or keyboard_walk:
            suspicious += 1

    return (suspicious / len(alpha_tokens)) >= 0.6


def _has_unsegmented_token(tokens: list[str]) -> bool:
    """Allow longer agglutinative words in Indic scripts than in ASCII text."""
    for raw_token in tokens:
        token = raw_token.strip(TRIM_PUNCT)
        if not token:
            continue
        is_ascii = all(ord(ch) < 128 for ch in token)
        limit = 24 if is_ascii else 48
        if len(token) >= limit:
            return True
    return False


def preprocess_complaint(
    raw_text: str,
    *,
    max_chars: int = 1500,
    run_gates: bool = True,
) -> PreprocessResult:
    """Clean complaint text and flag adversarial or non-actionable inputs.

    Set run_gates=False when preprocessing labelled reference CSV rows so
    training examples share the same normalized text space without rejection.
    """
    original = raw_text if isinstance(raw_text, str) else ""
    flags: list[str] = []
    reasons: list[str] = []
    hard_review = False

    # 1. Safe Unicode normalization + invisible/bidi stripping
    text, removed_invisible = _normalize_unicode_safe(original)
    if removed_invisible:
        flags.append("invisible_chars_stripped")

    # 2. Check adversarial/injection patterns BEFORE stripping tags
    for flag_name, pattern in STRONG_MANIPULATION_PATTERNS:
        if pattern.search(text):
            flags.append(flag_name)
            reasons.append("Possible manipulation, markup, or override attempt detected")
            hard_review = True
            break

    # 3. Strip HTML/markup tags without breaking simple '< 5' comparisons
    no_html = HTML_TAG_RE.sub(" ", text)
    if no_html != text:
        flags.append("html_stripped")
        text = no_html

    # 4. Redact URLs, emails, Aadhaar, phone numbers, and long numeric IDs
    pii_count = 0
    for pattern in (URL_RE, EMAIL_RE, AADHAAR_GROUPED_RE, PHONE_RE, LONG_DIGITS_RE):
        text, count = pattern.subn(" ", text)
        pii_count += count
    if pii_count > 0:
        flags.append("pii_redacted")

    # 5. Normalize spam punctuation, elongated letters, repeated words, whitespace
    collapsed_ws = WHITESPACE_RE.sub(" ", text).strip()
    text_norm = REPEATED_PUNCT_RE.sub(r"\1", text)
    text_norm = ELONGATED_LETTER_RE.sub(r"\1\1", text_norm)
    text_norm = REPEATED_WORD_RE.sub(r"\1", text_norm)
    text_norm = WHITESPACE_RE.sub(" ", text_norm).strip()
    if text_norm != collapsed_ws:
        flags.append("noise_normalized")
    text = text_norm

    # 6. Word-boundary truncation for wall-of-text inputs
    was_truncated = False
    if len(text) > max_chars:
        cut = text[:max_chars].rsplit(" ", 1)[0]
        text = cut if len(cut) >= max_chars // 2 else text[:max_chars]
        flags.append("truncated")
        was_truncated = True

    # 7. Deterministic Manual Review gates (zero API calls when triggered)
    if run_gates:
        wchars = _word_chars(text)
        tokens = text.split()
        alpha_num_tokens = [token for token in tokens if _word_chars(token)]

        if not text:
            flags.append("empty_after_clean")
            reasons.append("No usable complaint text remained after removing noise or PII")
            hard_review = True
        elif not wchars:
            flags.append("symbols_or_numbers_only")
            reasons.append("Contains only symbols, emojis, or numbers")
            hard_review = True
        elif len(wchars) < 5 or (len(alpha_num_tokens) == 1 and len(wchars) < 9):
            flags.append("too_short_or_vague")
            reasons.append("Complaint is too short to route reliably")
            hard_review = True
        elif len(wchars) >= 12 and len({ch.lower() for ch in wchars}) <= 2:
            flags.append("repetitive_chars")
            reasons.append("Repeated characters detected")
            hard_review = True
        elif _has_unsegmented_token(alpha_num_tokens):
            flags.append("unsegmented_gibberish")
            reasons.append("Contains an unusually long unbroken string")
            hard_review = True
        elif len(alpha_num_tokens) >= 10 and (
            len({token.lower() for token in alpha_num_tokens}) / len(alpha_num_tokens) < 0.30
        ):
            flags.append("repetitive_spam")
            reasons.append("Repeated-word spam detected")
            hard_review = True
        elif _looks_like_latin_gibberish(alpha_num_tokens, wchars):
            flags.append("gibberish_text")
            reasons.append("Input looks like gibberish or keyboard mash")
            hard_review = True

    return PreprocessResult(
        raw_text=original,
        cleaned_text=text,
        flags=flags,
        reasons=list(dict.fromkeys(reasons)),
        hard_manual_review=hard_review,
        pii_redacted_count=pii_count,
        was_truncated=was_truncated,
        was_modified=(text != original.strip()),
    )