"""Explainable resume scoring engine (100 points total).

Weights:
  - Skills:         50 points
  - Similarity:     25 points
  - Experience:     15 points
  - Certifications: 10 points

Guarantees:
  - Predicted category NEVER affects the score.
  - Every matched skill and certification includes the exact resume line
    as evidence.
  - When blind_mode=True, PII and gender words are redacted BEFORE
    matching and evidence extraction so no identifying text leaks.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from backend.config import (
    WEIGHT_CERTIFICATIONS,
    WEIGHT_EXPERIENCE,
    WEIGHT_SIMILARITY,
    WEIGHT_SKILLS,
)
from backend.extractor import (
    extract_certifications,
    extract_experience,
    extract_jd_requirements,
    extract_skills,
    load_skills_catalog,
)
from backend.matcher import SemanticMatcher
from backend.redactor import detect_candidate_name, redact_text


def score_candidate(
    job_description: str,
    resume_text: str,
    filename: str,
    matcher: SemanticMatcher,
    catalog: dict[str, Any] | None = None,
    jd_requirements: dict[str, Any] | None = None,
    blind_mode: bool = False,
    predicted_category: str | None = None,
    category_confidence: float | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Extract attributes and compute a transparent 100-point score for one resume."""
    if catalog is None:
        catalog = load_skills_catalog()
    if jd_requirements is None:
        jd_requirements = extract_jd_requirements(job_description, catalog=catalog)

    detected_name = detect_candidate_name(resume_text, filename=filename)

    # In blind mode, redact PII & gender terms BEFORE matching and evidence capture
    analysis_text = (
        redact_text(resume_text, candidate_name=detected_name, filename=filename)
        if blind_mode
        else resume_text
    )

    # 1. Extract skills, certifications, and non-overlapping work experience
    cand_skills = extract_skills(analysis_text, catalog=catalog)
    cand_certs = extract_certifications(analysis_text, catalog=catalog)
    exp_info = extract_experience(analysis_text, today=today)

    # 2. Skills score (0-50)
    jd_skills: list[str] = jd_requirements["skills"]
    matched_skills: list[dict[str, Any]] = []
    missing_skills: list[dict[str, Any]] = []

    if jd_skills:
        for skill in jd_skills:
            if skill in cand_skills:
                item = cand_skills[skill]
                matched_skills.append(
                    {
                        "skill": skill,
                        "category": item["category"],
                        "matched_term": item["matched_term"],
                        "evidence_line": item["evidence_line"],
                        "line_number": item["line_number"],
                        "status": "matched",
                    }
                )
            else:
                skill_cat = catalog.get("skills", {}).get(skill, {}).get("category", "General")
                missing_skills.append(
                    {
                        "skill": skill,
                        "category": skill_cat,
                        "matched_term": None,
                        "evidence_line": None,
                        "line_number": None,
                        "status": "missing",
                    }
                )
        skills_ratio = len(matched_skills) / len(jd_skills)
        skills_score = round(skills_ratio * WEIGHT_SKILLS, 2)
        skills_explanation = (
            f"Matched {len(matched_skills)} of {len(jd_skills)} JD skills "
            f"({skills_ratio * 100:.0f}% × {WEIGHT_SKILLS:.0f} = {skills_score:.2f} pts)."
        )
    else:
        # Transparent fallback when JD has no skills from skills.json
        skills_ratio = 0.0
        skills_score = 0.0
        skills_explanation = (
            "No catalog skills were detected in the job description; "
            "add terms to backend/skills.json if needed (0.00 / 50 pts)."
        )

    extra_skills = [
        item for name, item in sorted(cand_skills.items()) if name not in set(jd_skills)
    ]

    # 3. Semantic similarity score (0-25)
    sim_result = matcher.compute_similarity(job_description, analysis_text)
    sim_raw = float(sim_result["score"])
    similarity_score = round(sim_raw * WEIGHT_SIMILARITY, 2)
    similarity_explanation = (
        f"Similarity {sim_raw:.3f} × {WEIGHT_SIMILARITY:.0f} = {similarity_score:.2f} pts "
        f"using {sim_result['method']}."
    )

    # 4. Experience score (0-15)
    required_years = float(jd_requirements["required_years"])
    cand_years = float(exp_info["total_years"])
    if required_years > 0:
        exp_ratio = min(1.0, cand_years / required_years)
        experience_score = round(exp_ratio * WEIGHT_EXPERIENCE, 2)
        experience_explanation = (
            f"{cand_years:.1f} yrs detected vs {required_years:.1f} yrs required "
            f"({exp_ratio * 100:.0f}% × {WEIGHT_EXPERIENCE:.0f} = {experience_score:.2f} pts). "
            "Education dates and overlapping months excluded."
        )
    else:
        experience_score = WEIGHT_EXPERIENCE
        experience_explanation = (
            f"No minimum years specified in JD; awarded full {WEIGHT_EXPERIENCE:.0f} pts "
            f"({cand_years:.1f} yrs work experience detected)."
        )

    # 5. Certifications score (0-10)
    jd_certs: list[str] = jd_requirements["certifications"]
    matched_certs: list[dict[str, Any]] = []
    missing_certs: list[str] = []

    if jd_certs:
        for cert in jd_certs:
            if cert in cand_certs:
                matched_certs.append(cand_certs[cert])
            else:
                missing_certs.append(cert)
        cert_ratio = len(matched_certs) / len(jd_certs)
        cert_score = round(cert_ratio * WEIGHT_CERTIFICATIONS, 2)
        cert_explanation = (
            f"Matched {len(matched_certs)} of {len(jd_certs)} JD certification(s) "
            f"({cert_ratio * 100:.0f}% × {WEIGHT_CERTIFICATIONS:.0f} = {cert_score:.2f} pts)."
        )
    else:
        # When JD doesn't require a specific cert, reward up to 2 relevant certifications
        found_list = list(cand_certs.values())
        cert_ratio = min(1.0, len(found_list) / 2.0)
        cert_score = round(cert_ratio * WEIGHT_CERTIFICATIONS, 2)
        matched_certs = found_list
        cert_explanation = (
            f"No specific certifications required in JD; {len(found_list)} found "
            f"(capped at 2 for full score → {cert_score:.2f} / {WEIGHT_CERTIFICATIONS:.0f} pts)."
        )

    total_score = round(
        skills_score + similarity_score + experience_score + cert_score, 2
    )

    return {
        "display_name": detected_name,
        "original_filename": filename,
        "total_score": total_score,
        "scores": {
            "skills": skills_score,
            "similarity": similarity_score,
            "experience": experience_score,
            "certifications": cert_score,
        },
        "explanations": {
            "skills": skills_explanation,
            "similarity": similarity_explanation,
            "experience": experience_explanation,
            "certifications": cert_explanation,
        },
        "similarity_raw": sim_raw,
        "similarity_method": sim_result["method"],
        "similarity_note": sim_result["note"],
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "all_candidate_skills": sorted(cand_skills.keys()),
        "certifications": matched_certs,
        "all_certifications": list(cand_certs.values()),
        "missing_certifications": missing_certs,
        "experience": exp_info,
        # Informational only — NEVER added to total_score!
        "predicted_category": predicted_category,
        "category_confidence": category_confidence,
        "blind_mode": blind_mode,
        "preview_text": analysis_text[:4000],
    }
