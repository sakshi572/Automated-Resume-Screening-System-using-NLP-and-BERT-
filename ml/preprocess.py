"""Data preprocessing pipeline for the Kaggle Resume Dataset (snehaanbhawal).

Expected input: data/raw/Resume.csv with columns `Resume_str` and `Category`.
Output: data/processed/resumes_cleaned.csv with `Category`, `Resume_str`, `Clean_Resume`.

What this script cleans:
- HTML tags and HTML entities (e.g. `&amp;`, `&nbsp;`)
- URLs (`http://...`, `https://...`, `www....`)
- Email addresses
- Phone numbers
- Repeated whitespace and stray control characters

What this script deliberately preserves:
- Technical terms containing symbols such as `C++`, `C#`, `F#`, `.NET`,
  `Node.js`, `CI/CD`, and `PL/SQL`.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import pandas as pd

# Allow running directly as `python ml/preprocess.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import PROCESSED_DATA_PATH, RAW_DATA_PATH

REQUIRED_COLUMNS = {"Resume_str", "Category"}

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Broad candidate regex; digit-count validation in strip_phones avoids stripping year ranges like 2020-2024
PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,5}\)[\s.\-]?|\d{2,5}[\s.\-])\d{3,5}(?:[\s.\-]\d{3,5})?(?!\w)|(?<!\w)\+?\d{10,13}(?!\w)"
)
YEAR_RANGE_RE = re.compile(r"^(?:19|20)\d{2}[\s.\-]+(?:19|20)\d{2}$")


def strip_phones(text: str) -> str:
    """Remove phone numbers (10-15 digits) without stripping year ranges like 2020-2024."""
    def _replace(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if YEAR_RANGE_RE.match(val):
            return val
        digits = sum(ch.isdigit() for ch in val)
        if 10 <= digits <= 15:
            return " "
        return val

    return PHONE_CANDIDATE_RE.sub(_replace, text)


# Keep alphanumeric characters, whitespace, and tech-symbol characters (+ # . / -)
# while removing noisy punctuation such as bullets, brackets, quotes, and pipes.
NOISY_CHARS_RE = re.compile(r"[^\w\s+#./\-]")
MULTI_DOT_RE = re.compile(r"\.{2,}")
MULTI_DASH_RE = re.compile(r"[-_]{2,}")
WHITESPACE_RE = re.compile(r"\s+")

MISSING_DATASET_MESSAGE = """
Dataset not found at: {path}

Please download the Kaggle "Resume Dataset" by snehaanbhawal:
  https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

Steps:
  1. Download and unzip the archive from Kaggle.
  2. Copy Resume.csv into: {path}
  3. Confirm it contains columns: Resume_str, Category
  4. Re-run: python ml/preprocess.py
""".strip()


def clean_resume_text(text: str) -> str:
    """Clean a raw resume string while preserving programming terms like C++ and C#."""
    if not isinstance(text, str):
        return ""

    # 1. Decode HTML entities and strip HTML tags
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)

    # 2. Remove URLs, emails, and phone numbers
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = strip_phones(cleaned)

    # 3. Normalize Unicode non-breaking spaces and bullets
    cleaned = cleaned.replace("\xa0", " ").replace("\u200b", " ")

    # 4. Keep word chars plus +, #, ., /, - so terms like C++, C#, .NET,
    #    Node.js, and CI/CD stay intact.
    cleaned = NOISY_CHARS_RE.sub(" ", cleaned)
    cleaned = MULTI_DOT_RE.sub(" ", cleaned)
    cleaned = MULTI_DASH_RE.sub(" ", cleaned)

    # 5. Strip isolated punctuation tokens that are not part of a tech term
    tokens: list[str] = []
    for tok in cleaned.split():
        # Preserve tokens containing letters/digits even with trailing ++ or #
        if any(ch.isalnum() for ch in tok):
            # Remove leading/trailing stray slashes or dashes; keep leading dot for .NET
            tok = tok.strip("/-")
            if tok.endswith(".") and tok.lower() not in {"inc.", "ltd."}:
                tok = tok.rstrip(".")
            if any(ch.isalnum() for ch in tok):
                tokens.append(tok)

    return WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a DataFrame with Resume_str and Category columns and report stats."""
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Input CSV is missing required column(s): {sorted(missing_cols)}. "
            f"Found columns: {list(df.columns)}"
        )

    raw_rows = len(df)
    work = df[["Category", "Resume_str"]].copy()

    # Drop rows with missing or whitespace-only Resume_str or Category
    work["Category"] = work["Category"].fillna("").astype(str).str.strip()
    work["Resume_str"] = work["Resume_str"].fillna("").astype(str).str.strip()
    non_empty_mask = (work["Category"] != "") & (work["Resume_str"] != "")
    work = work.loc[non_empty_mask].copy()
    empty_removed = raw_rows - len(work)

    # Drop exact raw duplicates first for speed
    before_raw_dup = len(work)
    work = work.drop_duplicates(subset=["Resume_str"], keep="first").copy()
    raw_dups_removed = before_raw_dup - len(work)

    # Clean text
    work["Clean_Resume"] = work["Resume_str"].apply(clean_resume_text)

    # Drop rows that became empty after cleaning
    before_post_empty = len(work)
    work = work.loc[work["Clean_Resume"].str.len() > 0].copy()
    empty_after_clean = before_post_empty - len(work)

    # Drop duplicates whose cleaned text is identical
    before_clean_dup = len(work)
    work = work.drop_duplicates(subset=["Clean_Resume"], keep="first").copy()
    clean_dups_removed = before_clean_dup - len(work)

    work = work.reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows,
        "empty_removed": empty_removed + empty_after_clean,
        "duplicates_removed": raw_dups_removed + clean_dups_removed,
        "final_rows": len(work),
        "num_categories": int(work["Category"].nunique()),
    }
    return work, stats


def run_preprocessing(
    input_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> dict[str, int]:
    """Load Resume.csv, clean it, save to processed CSV, and return stats."""
    if not input_path.exists():
        raise FileNotFoundError(MISSING_DATASET_MESSAGE.format(path=input_path))

    df = pd.read_csv(input_path)
    cleaned_df, stats = preprocess_dataframe(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean the Kaggle Resume Dataset (Resume_str, Category)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to raw Resume.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_PATH,
        help="Destination path for cleaned CSV",
    )
    args = parser.parse_args()

    try:
        stats = run_preprocessing(args.input, args.output)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Preprocessing failed: {exc}", file=sys.stderr)
        return 1

    print("Preprocessing completed successfully.")
    print(f"  Raw rows:           {stats['raw_rows']}")
    print(f"  Empty removed:      {stats['empty_removed']}")
    print(f"  Duplicates removed: {stats['duplicates_removed']}")
    print(f"  Final rows:         {stats['final_rows']}")
    print(f"  Unique categories:  {stats['num_categories']}")
    print(f"  Saved to:           {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
