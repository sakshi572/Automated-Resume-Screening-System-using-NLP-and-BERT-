"""SQLite storage layer for screenings, ranked candidates, and skill matches.

The normalized `skill_matches` table makes both the web API and Eclipse BIRT
skill-gap SQL reports simple, fast, and easy to explain.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import DB_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS screenings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    job_description TEXT NOT NULL,
    jd_skills_json TEXT NOT NULL,
    jd_certifications_json TEXT NOT NULL,
    jd_required_years REAL NOT NULL DEFAULT 0.0,
    blind_mode INTEGER NOT NULL DEFAULT 0,
    similarity_method TEXT NOT NULL,
    similarity_note TEXT,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    screening_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    display_name TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    total_score REAL NOT NULL,
    skills_score REAL NOT NULL,
    similarity_score REAL NOT NULL,
    experience_score REAL NOT NULL,
    certifications_score REAL NOT NULL,
    similarity_raw REAL NOT NULL,
    experience_years REAL NOT NULL,
    experience_months INTEGER NOT NULL,
    matched_skills_count INTEGER NOT NULL,
    missing_skills_count INTEGER NOT NULL,
    certifications_count INTEGER NOT NULL,
    predicted_category TEXT,
    category_confidence REAL,
    blind_mode INTEGER NOT NULL DEFAULT 0,
    explanations_json TEXT NOT NULL,
    experience_json TEXT NOT NULL,
    certifications_json TEXT NOT NULL,
    missing_certifications_json TEXT NOT NULL,
    extra_skills_json TEXT NOT NULL,
    preview_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (screening_id) REFERENCES screenings (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS skill_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    screening_id INTEGER NOT NULL,
    candidate_id INTEGER NOT NULL,
    skill TEXT NOT NULL,
    skill_category TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('matched', 'missing')),
    matched_term TEXT,
    evidence_line TEXT,
    line_number INTEGER,
    FOREIGN KEY (screening_id) REFERENCES screenings (id) ON DELETE CASCADE,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_candidates_screening ON candidates (screening_id, rank);
CREATE INDEX IF NOT EXISTS idx_skill_matches_screening ON skill_matches (screening_id, skill);
CREATE INDEX IF NOT EXISTS idx_skill_matches_candidate ON skill_matches (candidate_id);
"""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def save_screening(
    *,
    title: str,
    job_description: str,
    jd_requirements: dict[str, Any],
    blind_mode: bool,
    similarity_method: str,
    similarity_note: str,
    ranked_candidates: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Persist a screening run, its ranked candidates, and skill evidence rows."""
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO screenings (
                title, job_description, jd_skills_json, jd_certifications_json,
                jd_required_years, blind_mode, similarity_method, similarity_note,
                candidate_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                job_description,
                json.dumps(jd_requirements["skills"]),
                json.dumps(jd_requirements["certifications"]),
                float(jd_requirements["required_years"]),
                1 if blind_mode else 0,
                similarity_method,
                similarity_note,
                len(ranked_candidates),
                created_at,
            ),
        )
        screening_id = int(cur.lastrowid)

        for rank, cand in enumerate(ranked_candidates, start=1):
            display_name = f"Candidate {rank}" if blind_mode else cand["display_name"]
            stored_filename = (
                f"anonymized_{rank}" if blind_mode else cand["original_filename"]
            )
            c_cur = conn.execute(
                """
                INSERT INTO candidates (
                    screening_id, rank, display_name, original_filename,
                    total_score, skills_score, similarity_score, experience_score,
                    certifications_score, similarity_raw, experience_years,
                    experience_months, matched_skills_count, missing_skills_count,
                    certifications_count, predicted_category, category_confidence,
                    blind_mode, explanations_json, experience_json,
                    certifications_json, missing_certifications_json,
                    extra_skills_json, preview_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    screening_id,
                    rank,
                    display_name,
                    stored_filename,
                    cand["total_score"],
                    cand["scores"]["skills"],
                    cand["scores"]["similarity"],
                    cand["scores"]["experience"],
                    cand["scores"]["certifications"],
                    cand["similarity_raw"],
                    cand["experience"]["total_years"],
                    cand["experience"]["total_months"],
                    len(cand["matched_skills"]),
                    len(cand["missing_skills"]),
                    len(cand["certifications"]),
                    cand["predicted_category"],
                    cand["category_confidence"],
                    1 if blind_mode else 0,
                    json.dumps(cand["explanations"]),
                    json.dumps(cand["experience"]),
                    json.dumps(cand["certifications"]),
                    json.dumps(cand["missing_certifications"]),
                    json.dumps(cand["extra_skills"]),
                    cand["preview_text"],
                    created_at,
                ),
            )
            candidate_id = int(c_cur.lastrowid)

            skill_rows = []
            for item in cand["matched_skills"]:
                skill_rows.append(
                    (
                        screening_id,
                        candidate_id,
                        item["skill"],
                        item["category"],
                        "matched",
                        item["matched_term"],
                        item["evidence_line"],
                        item["line_number"],
                    )
                )
            for item in cand["missing_skills"]:
                skill_rows.append(
                    (
                        screening_id,
                        candidate_id,
                        item["skill"],
                        item["category"],
                        "missing",
                        None,
                        None,
                        None,
                    )
                )
            if skill_rows:
                conn.executemany(
                    """
                    INSERT INTO skill_matches (
                        screening_id, candidate_id, skill, skill_category,
                        status, matched_term, evidence_line, line_number
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    skill_rows,
                )

        conn.commit()

    return get_screening_by_id(screening_id, db_path=db_path)  # type: ignore[return-value]


def _serialize_candidate(row: sqlite3.Row, skill_rows: list[sqlite3.Row]) -> dict[str, Any]:
    matched = []
    missing = []
    for sr in skill_rows:
        item = {
            "skill": sr["skill"],
            "category": sr["skill_category"],
            "status": sr["status"],
            "matched_term": sr["matched_term"],
            "evidence_line": sr["evidence_line"],
            "line_number": sr["line_number"],
        }
        if sr["status"] == "matched":
            matched.append(item)
        else:
            missing.append(item)

    return {
        "id": row["id"],
        "screening_id": row["screening_id"],
        "rank": row["rank"],
        "display_name": row["display_name"],
        "original_filename": row["original_filename"],
        "total_score": row["total_score"],
        "scores": {
            "skills": row["skills_score"],
            "similarity": row["similarity_score"],
            "experience": row["experience_score"],
            "certifications": row["certifications_score"],
        },
        "similarity_raw": row["similarity_raw"],
        "experience_years": row["experience_years"],
        "experience_months": row["experience_months"],
        "matched_skills_count": row["matched_skills_count"],
        "missing_skills_count": row["missing_skills_count"],
        "certifications_count": row["certifications_count"],
        "predicted_category": row["predicted_category"],
        "category_confidence": row["category_confidence"],
        "blind_mode": bool(row["blind_mode"]),
        "explanations": json.loads(row["explanations_json"]),
        "experience": json.loads(row["experience_json"]),
        "certifications": json.loads(row["certifications_json"]),
        "missing_certifications": json.loads(row["missing_certifications_json"]),
        "extra_skills": json.loads(row["extra_skills_json"]),
        "matched_skills": matched,
        "missing_skills": missing,
        "preview_text": row["preview_text"],
        "created_at": row["created_at"],
    }


def list_screenings(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                s.id,
                s.title,
                s.blind_mode,
                s.similarity_method,
                s.candidate_count,
                s.jd_required_years,
                s.jd_skills_json,
                s.created_at,
                MAX(c.total_score) AS top_score,
                AVG(c.total_score) AS avg_score
            FROM screenings s
            LEFT JOIN candidates c ON c.screening_id = s.id
            GROUP BY s.id
            ORDER BY s.id DESC
            """
        ).fetchall()

    return [
        {
            "id": r["id"],
            "title": r["title"],
            "blind_mode": bool(r["blind_mode"]),
            "similarity_method": r["similarity_method"],
            "candidate_count": r["candidate_count"],
            "jd_required_years": r["jd_required_years"],
            "jd_skills_count": len(json.loads(r["jd_skills_json"])),
            "top_score": round(float(r["top_score"]), 2) if r["top_score"] is not None else 0.0,
            "avg_score": round(float(r["avg_score"]), 2) if r["avg_score"] is not None else 0.0,
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_screening_by_id(screening_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        s_row = conn.execute(
            "SELECT * FROM screenings WHERE id = ?", (screening_id,)
        ).fetchone()
        if s_row is None:
            return None

        c_rows = conn.execute(
            "SELECT * FROM candidates WHERE screening_id = ? ORDER BY rank ASC",
            (screening_id,),
        ).fetchall()
        sm_rows = conn.execute(
            "SELECT * FROM skill_matches WHERE screening_id = ? ORDER BY skill ASC",
            (screening_id,),
        ).fetchall()

    skills_by_candidate: dict[int, list[sqlite3.Row]] = {}
    for sr in sm_rows:
        skills_by_candidate.setdefault(int(sr["candidate_id"]), []).append(sr)

    candidates = [
        _serialize_candidate(cr, skills_by_candidate.get(int(cr["id"]), []))
        for cr in c_rows
    ]

    # Aggregate skill gap summary across this screening
    gap_map: dict[str, dict[str, Any]] = {}
    for sr in sm_rows:
        entry = gap_map.setdefault(
            sr["skill"],
            {
                "skill": sr["skill"],
                "category": sr["skill_category"],
                "matched": 0,
                "missing": 0,
            },
        )
        entry[sr["status"]] += 1

    total_cands = len(candidates) or 1
    skill_gap = sorted(
        [
            {
                **v,
                "coverage_pct": round((v["matched"] / total_cands) * 100, 1),
            }
            for v in gap_map.values()
        ],
        key=lambda x: (x["coverage_pct"], x["skill"]),
    )

    return {
        "id": s_row["id"],
        "title": s_row["title"],
        "job_description": s_row["job_description"],
        "jd_skills": json.loads(s_row["jd_skills_json"]),
        "jd_certifications": json.loads(s_row["jd_certifications_json"]),
        "jd_required_years": s_row["jd_required_years"],
        "blind_mode": bool(s_row["blind_mode"]),
        "similarity_method": s_row["similarity_method"],
        "similarity_note": s_row["similarity_note"],
        "candidate_count": s_row["candidate_count"],
        "created_at": s_row["created_at"],
        "candidates": candidates,
        "skill_gap": skill_gap,
    }


def get_candidate_by_id(candidate_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        c_row = conn.execute(
            "SELECT * FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        if c_row is None:
            return None
        s_row = conn.execute(
            "SELECT id, title, similarity_method, jd_required_years, jd_skills_json FROM screenings WHERE id = ?",
            (c_row["screening_id"],),
        ).fetchone()
        sm_rows = conn.execute(
            "SELECT * FROM skill_matches WHERE candidate_id = ? ORDER BY skill ASC",
            (candidate_id,),
        ).fetchall()

    result = _serialize_candidate(c_row, sm_rows)
    if s_row:
        result["screening_title"] = s_row["title"]
        result["similarity_method"] = s_row["similarity_method"]
        result["jd_required_years"] = s_row["jd_required_years"]
        result["jd_skills_count"] = len(json.loads(s_row["jd_skills_json"]))
    return result


def delete_screening(screening_id: int, db_path: Path = DB_PATH) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM screenings WHERE id = ?", (screening_id,))
        conn.commit()
        return cur.rowcount > 0
