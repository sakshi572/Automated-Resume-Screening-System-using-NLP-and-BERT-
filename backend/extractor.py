"""Rule-based NLP extraction for skills, certifications, and work experience.

Design highlights:
- Skills and synonyms come from editable `backend/skills.json`.
- Custom regex boundaries prevent false positives (e.g., `Java` won't match
  `JavaScript`, `C` won't match `C++` or `CSS`, `Go` won't match `Google`),
  while keeping symbol-heavy skills (`C++`, `C#`, `.NET`) accurate.
- Experience date-range parsing ignores Education/Academic/Certification
  sections and merges overlapping month intervals so dual roles are never
  double-counted.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from backend.config import SKILLS_FILE

# Month name lookup (full and abbreviated)
MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Section headers to classify resume blocks
SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "experience": re.compile(
        r"^(?:work\s+experience|professional\s+experience|employment(?:\s+history)?|experience|work\s+history|career\s+history|internships?)\s*:?$",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education|academic(?:\s+background|\s+qualifications)?|qualifications|scholastic\s+achievements?|coursework)\s*:?$",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:projects?|academic\s+projects?|personal\s+projects?|key\s+projects?)\s*:?$",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^(?:certifications?|licenses?\s*(?:&|and)\s*certifications?|certificates?|courses?\s*(?:&|and)\s*certifications?|training)\s*:?$",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:skills?|technical\s+skills?|core\s+competencies|technologies|tech\s+stack|tools?\s*(?:&|and)\s*technologies)\s*:?$",
        re.IGNORECASE,
    ),
    "summary": re.compile(
        r"^(?:summary|professional\s+summary|objective|career\s+objective|profile|about\s+me)\s*:?$",
        re.IGNORECASE,
    ),
    "awards": re.compile(
        r"^(?:awards?|honors?|achievements?|publications?|volunteer(?:ing)?|extra[- ]curricular|languages?|references?)\s*:?$",
        re.IGNORECASE,
    ),
}

# Lines strongly indicating education even if placed without a clear header
EDUCATION_LINE_RE = re.compile(
    r"\b("
    r"b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?sc|m\.?\s?sc|"
    r"bachelor(?:'s)?|master(?:'s)?|ph\.?\s?d|diploma|high\s+school|"
    r"university|college|institute\s+of\s+technology|polytechnic|"
    r"cgpa|gpa|grade\s+point|graduated|graduation|b\.?\s?com|m\.?\s?ba|bca|mca"
    r")\b",
    re.IGNORECASE,
)

# Date range regex patterns
MONTH_TOKEN = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
PRESENT_TOKEN = r"(?:present|current|now|ongoing|till\s+date|to\s+date)"
SEP_TOKEN = r"(?:\s*(?:[-–—]|to)\s*)"

# 1) "Jan 2021 - Present" or "January 2020 to Dec 2022" or "Mar'21 - Sep'23"
MONTH_YEAR_RANGE_RE = re.compile(
    rf"(?P<sm>{MONTH_TOKEN})\.?\s*'?(?P<sy>(?:19|20)\d{{2}}|\d{{2}})"
    rf"{SEP_TOKEN}"
    rf"(?:(?P<ep>{PRESENT_TOKEN})|(?P<em>{MONTH_TOKEN})\.?\s*'?(?P<ey>(?:19|20)\d{{2}}|\d{{2}}))",
    re.IGNORECASE,
)

# 2) "06/2020 - 08/2022" or "06/2020 - Present"
NUM_MONTH_RANGE_RE = re.compile(
    rf"(?<!\d)(?P<sm>0?[1-9]|1[0-2])/(?P<sy>(?:19|20)\d{{2}})"
    rf"{SEP_TOKEN}"
    rf"(?:(?P<ep>{PRESENT_TOKEN})|(?P<em>0?[1-9]|1[0-2])/(?P<ey>(?:19|20)\d{{2}}))",
    re.IGNORECASE,
)

# 3) "2020 - 2023" or "2021 - Present" (only used if line has no month-level range)
YEAR_ONLY_RANGE_RE = re.compile(
    rf"(?<!\d)(?P<sy>(?:19|20)\d{{2}}){SEP_TOKEN}(?:(?P<ep>{PRESENT_TOKEN})|(?P<ey>(?:19|20)\d{{2}}))(?!\d)",
    re.IGNORECASE,
)

# Extract required minimum experience from a Job Description
JD_EXPERIENCE_RE = re.compile(
    r"(?:minimum|at\s+least|min\.?)?\s*(\d{1,2})(?:\s*\+|\s*[-–to]+\s*\d{1,2})?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w\s]{0,25})?(?:experience|exp\.?)",
    re.IGNORECASE,
)

# Heuristic regex for extra certifications not in skills.json
CERT_LINE_RE = re.compile(
    r"\b("
    r"certified\s+[A-Za-z0-9\s+#./\-]{3,45}|"
    r"certificate\s+(?:in|of)\s+[A-Za-z0-9\s+#./\-]{3,45}|"
    r"[A-Za-z0-9+#.\-/ ]{3,35}\s+certification"
    r")\b",
    re.IGNORECASE,
)


def load_skills_catalog(skills_path: Path = SKILLS_FILE) -> dict[str, Any]:
    """Load editable skills, synonyms, and certifications from JSON."""
    data = json.loads(skills_path.read_text(encoding="utf-8"))
    return data


def _build_term_pattern(term: str) -> re.Pattern[str]:
    """Build a boundary-safe regex that preserves symbols like C++, C#, .NET."""
    escaped = re.escape(term.strip())
    # Left boundary: cannot be preceded by alphanumeric, underscore, or '+'/'#'
    # For terms starting with '.', also disallow being preceded by a word char (e.g. "foo.net")
    if term.strip().startswith("."):
        left = r"(?<![A-Za-z0-9_])"
    else:
        left = r"(?<![A-Za-z0-9_])"

    # Right boundary: cannot be followed by alphanumeric, underscore, '+', or '#'
    # (prevents 'C' matching 'C++'/'C#', 'Java' matching 'JavaScript', 'Go' matching 'Google')
    right = r"(?![A-Za-z0-9_+#])"

    # Special case: single-letter skill "C" or "R" must not match inside "C++", "C#", or initials like "R."
    if term.strip().upper() in {"C", "R"}:
        right = r"(?![A-Za-z0-9_+#\.])"
        left = r"(?<![A-Za-z0-9_./\-])"

    # Special case: "Go" vs common English verb "go" — require capitalized "Go" or tech context
    flags = 0 if term.strip() in {"Go", "R", "C"} else re.IGNORECASE

    return re.compile(f"{left}{escaped}{right}", flags)


def _compile_skill_matchers(catalog: dict[str, Any]) -> list[tuple[str, str, list[re.Pattern[str]]]]:
    compiled: list[tuple[str, str, list[re.Pattern[str]]]] = []
    skills: dict[str, dict[str, Any]] = catalog.get("skills", {})
    for canonical, meta in skills.items():
        category = meta.get("category", "General")
        terms = [canonical, *meta.get("synonyms", [])]
        # Prefer longer aliases first so specific names match cleanly
        terms = sorted({t.strip() for t in terms if t.strip()}, key=len, reverse=True)
        patterns = [_build_term_pattern(t) for t in terms]
        compiled.append((canonical, category, patterns))
    return compiled


def extract_skills(
    text: str,
    catalog: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract canonical skills with category and exact resume line evidence."""
    if not text:
        return {}
    if catalog is None:
        catalog = load_skills_catalog()

    matchers = _compile_skill_matchers(catalog)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    found: dict[str, dict[str, Any]] = {}

    for canonical, category, patterns in matchers:
        for idx, line in enumerate(lines, start=1):
            matched_term: str | None = None
            for pat in patterns:
                m = pat.search(line)
                if m:
                    matched_term = m.group(0)
                    break
            if matched_term:
                found[canonical] = {
                    "skill": canonical,
                    "category": category,
                    "matched_term": matched_term,
                    "evidence_line": line,
                    "line_number": idx,
                }
                break  # First strong line as evidence

    return found


def _split_into_sections(text: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Group resume lines under detected section names."""
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    current_name = "header"
    current_lines: list[tuple[int, str]] = []

    for idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        # Short standalone lines are candidates for section headers
        detected: str | None = None
        if len(line) <= 45:
            clean_header = re.sub(r"[^A-Za-z0-9\s&/\-:]", "", line).strip()
            for sec_name, pat in SECTION_PATTERNS.items():
                if pat.match(clean_header):
                    detected = sec_name
                    break

        if detected:
            if current_lines:
                sections.append((current_name, current_lines))
            current_name = detected
            current_lines = []
        else:
            current_lines.append((idx, line))

    if current_lines:
        sections.append((current_name, current_lines))

    return sections


def extract_certifications(
    text: str,
    catalog: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract known certifications (and extra cert lines in certification sections)."""
    if not text:
        return {}
    if catalog is None:
        catalog = load_skills_catalog()

    cert_catalog: dict[str, list[str]] = catalog.get("certifications", {})
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    found: dict[str, dict[str, Any]] = {}

    # 1. Exact catalog + synonym matching anywhere in the document
    for canonical, aliases in cert_catalog.items():
        terms = sorted({canonical, *aliases}, key=len, reverse=True)
        for idx, line in enumerate(lines, start=1):
            if any(_build_term_pattern(t).search(line) for t in terms):
                found[canonical] = {
                    "certification": canonical,
                    "evidence_line": line,
                    "line_number": idx,
                    "source": "catalog",
                }
                break

    # 2. Additional heuristic extraction inside the Certifications section
    sections = _split_into_sections(text)
    for sec_name, sec_lines in sections:
        if sec_name != "certifications":
            continue
        for idx, line in sec_lines:
            # Skip lines already used as evidence for a catalog certification
            if any(item["line_number"] == idx for item in found.values()):
                continue
            if EDUCATION_LINE_RE.search(line):
                continue
            if CERT_LINE_RE.search(line) or (len(line) >= 6 and not line.endswith(":")):
                label = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", line).strip()
                if 4 <= len(label) <= 95 and label not in found:
                    found[label] = {
                        "certification": label,
                        "evidence_line": line,
                        "line_number": idx,
                        "source": "section",
                    }

    return found


def _normalize_year(year_str: str) -> int:
    year = int(year_str)
    if year < 100:
        return 2000 + year if year <= 35 else 1900 + year
    return year


def _month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


def _format_month_index(idx: int) -> str:
    year, month_zero = divmod(idx, 12)
    return f"{year:04d}-{month_zero + 1:02d}"


def merge_month_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent [start, end] inclusive month intervals."""
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def extract_experience(
    text: str,
    today: date | None = None,
) -> dict[str, Any]:
    """Calculate unique work experience months/years from non-education date ranges.

    Overlapping months across concurrent jobs are merged so they are never
    counted twice. Education, project, certification, and award sections are
    ignored.
    """
    if not text:
        return {
            "total_months": 0,
            "total_years": 0.0,
            "raw_ranges": [],
            "merged_ranges": [],
            "ignored_education_lines": 0,
        }

    ref_date = today or date.today()
    current_idx = _month_index(ref_date.year, ref_date.month)

    sections = _split_into_sections(text)
    has_explicit_experience = any(name == "experience" for name, _ in sections)

    raw_intervals: list[tuple[int, int]] = []
    raw_ranges_info: list[dict[str, Any]] = []
    ignored_edu = 0

    for sec_name, sec_lines in sections:
        # Skip non-work sections strictly
        if sec_name in {"education", "projects", "certifications", "awards", "skills"}:
            if sec_name == "education":
                ignored_edu += len(sec_lines)
            continue

        # If the resume has an explicit Experience section, ignore dates in header/summary
        if has_explicit_experience and sec_name != "experience":
            continue

        for line_no, line in sec_lines:
            # Guard against degree/university lines sneaking into experience
            if EDUCATION_LINE_RE.search(line):
                ignored_edu += 1
                continue

            matched_on_line = False

            # Pattern 1: Month Year - Month Year / Present
            for m in MONTH_YEAR_RANGE_RE.finditer(line):
                sm = MONTHS[m.group("sm").lower()[:3]]
                sy = _normalize_year(m.group("sy"))
                if m.group("ep"):
                    end_idx = current_idx
                else:
                    em = MONTHS[m.group("em").lower()[:3]]
                    ey = _normalize_year(m.group("ey"))
                    end_idx = _month_index(ey, em)

                start_idx = _month_index(sy, sm)
                if 1970 <= sy <= ref_date.year and start_idx <= end_idx <= current_idx + 12:
                    capped_end = min(end_idx, current_idx)
                    raw_intervals.append((start_idx, capped_end))
                    raw_ranges_info.append(
                        {
                            "raw": m.group(0),
                            "start": _format_month_index(start_idx),
                            "end": _format_month_index(capped_end),
                            "months": capped_end - start_idx + 1,
                            "line": line,
                            "line_number": line_no,
                        }
                    )
                    matched_on_line = True

            if matched_on_line:
                continue

            # Pattern 2: MM/YYYY - MM/YYYY / Present
            for m in NUM_MONTH_RANGE_RE.finditer(line):
                sm = int(m.group("sm"))
                sy = int(m.group("sy"))
                if m.group("ep"):
                    end_idx = current_idx
                else:
                    em = int(m.group("em"))
                    ey = int(m.group("ey"))
                    end_idx = _month_index(ey, em)

                start_idx = _month_index(sy, sm)
                if 1970 <= sy <= ref_date.year and start_idx <= end_idx <= current_idx + 12:
                    capped_end = min(end_idx, current_idx)
                    raw_intervals.append((start_idx, capped_end))
                    raw_ranges_info.append(
                        {
                            "raw": m.group(0),
                            "start": _format_month_index(start_idx),
                            "end": _format_month_index(capped_end),
                            "months": capped_end - start_idx + 1,
                            "line": line,
                            "line_number": line_no,
                        }
                    )
                    matched_on_line = True

            if matched_on_line:
                continue

            # Pattern 3: YYYY - YYYY / Present
            for m in YEAR_ONLY_RANGE_RE.finditer(line):
                sy = int(m.group("sy"))
                start_idx = _month_index(sy, 1)
                if m.group("ep"):
                    end_idx = current_idx
                else:
                    ey = int(m.group("ey"))
                    # Use Jan of end year for year-only difference (e.g. 2020-2022 = 24 months)
                    end_idx = _month_index(ey, 1) - 1 if ey > sy else _month_index(ey, 12)

                if 1970 <= sy <= ref_date.year and start_idx <= end_idx <= current_idx + 12:
                    capped_end = min(end_idx, current_idx)
                    raw_intervals.append((start_idx, capped_end))
                    raw_ranges_info.append(
                        {
                            "raw": m.group(0),
                            "start": _format_month_index(start_idx),
                            "end": _format_month_index(capped_end),
                            "months": capped_end - start_idx + 1,
                            "line": line,
                            "line_number": line_no,
                        }
                    )

    merged = merge_month_intervals(raw_intervals)
    total_months = sum(end - start + 1 for start, end in merged)
    total_years = round(total_months / 12.0, 2)

    return {
        "total_months": total_months,
        "total_years": total_years,
        "raw_ranges": raw_ranges_info,
        "merged_ranges": [
            {
                "start": _format_month_index(s),
                "end": _format_month_index(e),
                "months": e - s + 1,
            }
            for s, e in merged
        ],
        "ignored_education_lines": ignored_edu,
    }


def extract_jd_requirements(
    job_description: str,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract required skills, certifications, and minimum years from a JD."""
    if catalog is None:
        catalog = load_skills_catalog()

    skills = extract_skills(job_description, catalog=catalog)
    certs = extract_certifications(job_description, catalog=catalog)

    years_matches = [int(m.group(1)) for m in JD_EXPERIENCE_RE.finditer(job_description)]
    required_years = float(max(years_matches)) if years_matches else 0.0

    return {
        "skills": sorted(skills.keys()),
        "skill_details": skills,
        "certifications": sorted(certs.keys()),
        "certification_details": certs,
        "required_years": required_years,
    }
