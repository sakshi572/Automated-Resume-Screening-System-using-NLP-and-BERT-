"""Blind-mode PII and gender-indicator redaction.

When blind mode is enabled, we hide:
- Candidate name (best-effort header detection + anonymized display label)
- Contact info (emails, phone numbers)
- Links and social handles (URLs, LinkedIn, GitHub, portfolios)
- Gendered pronouns, honorifics, and gender nouns
"""

from __future__ import annotations

import re
from pathlib import Path

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:linkedin\.com|github\.com|gitlab\.com|bitbucket\.org|twitter\.com|x\.com|medium\.com)/\S+",
    re.IGNORECASE,
)
PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,5}\)[\s.\-]?|\d{2,5}[\s.\-])\d{3,5}(?:[\s.\-]\d{3,5})?(?!\w)|(?<!\w)\+?\d{10,13}(?!\w)"
)
YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}[\s.\-]+(?:19|20)\d{2}$")

# Handle patterns like "GitHub: johndoe" or "LinkedIn: /in/johndoe"
SOCIAL_LABEL_RE = re.compile(
    r"\b(linkedin|github|portfolio|website|twitter)\s*[:\-]\s*\S+",
    re.IGNORECASE,
)

# Gendered honorifics, pronouns, and explicit gender terms
GENDER_WORDS_RE = re.compile(
    r"\b("
    r"he|she|him|her|his|hers|himself|herself|"
    r"mr|mrs|ms|miss|sir|madam|ma'am|"
    r"male|female|man|woman|men|women|boy|girl|"
    r"gentleman|lady|gentlemen|ladies|"
    r"husband|wife|father|mother|son|daughter|brother|sister|"
    r"he/him|she/her|they/them"
    r")\b\.?",
    re.IGNORECASE,
)

# Lines starting with common non-name section headers
NON_NAME_WORDS = {
    "summary", "objective", "profile", "experience", "work", "education",
    "skills", "technical", "projects", "certifications", "certification",
    "resume", "curriculum", "vitae", "cv", "contact", "about", "languages",
    "awards", "publications", "references", "senior", "junior", "software",
    "engineer", "developer", "data", "scientist", "analyst", "manager",
    "architect", "consultant", "backend", "frontend", "fullstack", "devops",
    "intern", "lead", "principal", "email", "phone", "address", "location",
}


def detect_candidate_name(text: str, filename: str = "") -> str:
    """Best-effort candidate name detection from the top lines or filename."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:6]
    for line in lines:
        # Clean leading honorifics if present
        candidate_line = re.sub(r"^(?:mr|mrs|ms|miss|dr)\.?\s+", "", line, flags=re.IGNORECASE).strip()
        # Drop trailing contact separator like "Priya Nair | priya@..."
        if "|" in candidate_line:
            candidate_line = candidate_line.split("|", 1)[0].strip()
        if " - " in candidate_line:
            candidate_line = candidate_line.split(" - ", 1)[0].strip()

        # Skip lines containing email, digits, or URLs
        if any(ch.isdigit() for ch in candidate_line) or "@" in candidate_line or "http" in candidate_line.lower():
            continue

        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", candidate_line)
        if 2 <= len(words) <= 4 and len(candidate_line) <= 45:
            lowered = {w.lower() for w in words}
            if lowered.isdisjoint(NON_NAME_WORDS):
                return " ".join(words)

    # Fallback: prettify filename stem (e.g., "priya_nair_resume.pdf" -> "Priya Nair")
    if filename:
        stem = Path(filename).stem
        stem = re.sub(r"[_\-\.]+", " ", stem)
        stem = re.sub(r"\b(resume|cv|final|updated|draft|sample|v\d+)\b", "", stem, flags=re.IGNORECASE)
        stem = re.sub(r"\s+", " ", stem).strip()
        if stem:
            return stem.title()

    return "Unknown Candidate"


def _replace_phones(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if YEAR_RANGE_RE.match(val):
            return val
        digits = sum(ch.isdigit() for ch in val)
        if 10 <= digits <= 15:
            return "[PHONE]"
        return val

    return PHONE_CANDIDATE_RE.sub(_sub, text)


def redact_text(
    text: str,
    candidate_name: str | None = None,
    filename: str = "",
) -> str:
    """Redact candidate name, emails, phones, links, and gendered words."""
    if not text:
        return ""

    redacted = text

    # 1. Links & social handles first (before replacing individual tokens)
    redacted = URL_RE.sub("[LINK]", redacted)
    redacted = SOCIAL_LABEL_RE.sub(lambda m: f"{m.group(1)}: [LINK]", redacted)

    # 2. Contact details
    redacted = EMAIL_RE.sub("[EMAIL]", redacted)
    redacted = _replace_phones(redacted)

    # 3. Candidate name (full name + individual name tokens of length >= 3)
    names_to_hide: list[str] = []
    if candidate_name and candidate_name.lower() not in {"unknown candidate", ""}:
        names_to_hide.append(candidate_name)
    if filename:
        stem_name = detect_candidate_name("", filename)
        if stem_name.lower() not in {"unknown candidate", ""}:
            names_to_hide.append(stem_name)

    for full in sorted(set(names_to_hide), key=len, reverse=True):
        redacted = re.sub(re.escape(full), "[CANDIDATE]", redacted, flags=re.IGNORECASE)
        for part in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", full):
            if part.lower() not in NON_NAME_WORDS:
                redacted = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", redacted, flags=re.IGNORECASE)

    # 4. Explicit "Gender: Male/Female" or "Pronouns: ..." tags
    redacted = re.sub(
        r"\b(gender|sex|pronouns?)\s*[:\-]\s*[^\n|,;]+",
        r"\1: [REDACTED]",
        redacted,
        flags=re.IGNORECASE,
    )

    # 5. Gendered words, pronouns, and honorifics
    redacted = GENDER_WORDS_RE.sub("[REDACTED]", redacted)

    return redacted
