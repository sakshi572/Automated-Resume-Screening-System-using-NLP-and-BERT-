"""Tests for explainable 50/25/15/10 scoring, matcher fallback, and category independence."""

from datetime import date

from backend.matcher import METHOD_TFIDF, SemanticMatcher, chunk_text
from backend.scorer import score_candidate


def test_chunk_text_overlapping_windows() -> None:
    words = [f"word{i}" for i in range(420)]
    chunks = chunk_text(" ".join(words), chunk_size=180, overlap=40)
    assert len(chunks) == 3
    assert "word0" in chunks[0]
    assert "word419" in chunks[-1]
    # Check overlap between chunk 0 and chunk 1
    assert "word160" in chunks[0]
    assert "word160" in chunks[1]


def test_matcher_tfidf_fallback_reports_method() -> None:
    matcher = SemanticMatcher(force_tfidf=True)
    result = matcher.compute_similarity(
        "Python FastAPI SQL backend developer",
        "Experienced backend developer using Python, FastAPI, and SQL databases",
    )
    assert result["method"] == METHOD_TFIDF
    assert 0.0 < result["score"] <= 1.0


def test_scoring_weights_and_evidence_lines() -> None:
    matcher = SemanticMatcher(force_tfidf=True)
    jd = (
        "Hiring a Backend Engineer with 2+ years of experience in Python, FastAPI, "
        "SQL, Docker. AWS Certified Developer required."
    )
    resume = (
        "Rohan Deshmukh\n"
        "Experience\n"
        "Software Engineer | Jan 2022 - Dec 2023\n"
        "Built REST APIs in Python and FastAPI backed by SQL.\n"
        "Certifications\n"
        "AWS Certified Developer\n"
    )
    res = score_candidate(
        job_description=jd,
        resume_text=resume,
        filename="rohan.txt",
        matcher=matcher,
        today=date(2026, 12, 1),
    )

    # Skills: 4/5 (AWS, Python, FastAPI, SQL; missing Docker) => 40.00 / 50
    assert res["scores"]["skills"] == 40.0
    assert [m["skill"] for m in res["missing_skills"]] == ["Docker"]
    assert len(res["matched_skills"]) == 4
    for m in res["matched_skills"]:
        assert m["evidence_line"] is not None
        assert len(m["evidence_line"]) > 0

    # Experience: 24 months = 2.0 yrs vs 2.0 required => 15.0 / 15
    assert res["scores"]["experience"] == 15.0

    # Certifications: 1/1 => 10.0 / 10
    assert res["scores"]["certifications"] == 10.0

    # Similarity in [0, 25]
    assert 0.0 <= res["scores"]["similarity"] <= 25.0

    # Total equals exact sum of the 4 components
    expected_total = round(sum(res["scores"].values()), 2)
    assert res["total_score"] == expected_total
    assert 0.0 <= res["total_score"] <= 100.0


def test_predicted_category_does_not_affect_score() -> None:
    matcher = SemanticMatcher(force_tfidf=True)
    jd = "Need Python, SQL, Docker with 2 years experience."
    resume = "Experience\nDeveloper | Jan 2022 - Jan 2024\nUsed Python and SQL daily."

    res_a = score_candidate(
        jd, resume, "cand.txt", matcher,
        predicted_category="SOFTWARE-ENGINEERING", category_confidence=0.95,
    )
    res_b = score_candidate(
        jd, resume, "cand.txt", matcher,
        predicted_category="CHEF", category_confidence=0.10,
    )
    res_none = score_candidate(
        jd, resume, "cand.txt", matcher,
        predicted_category=None, category_confidence=None,
    )

    assert res_a["total_score"] == res_b["total_score"] == res_none["total_score"]
    assert res_a["scores"] == res_b["scores"] == res_none["scores"]


def test_blind_mode_redacts_evidence_and_preview() -> None:
    matcher = SemanticMatcher(force_tfidf=True)
    jd = "Seeking Python developer."
    resume = (
        "Kavya Verma\n"
        "kavya@example.com | +91 91234-56789\n"
        "Experience\n"
        "Engineer | Jan 2022 - Jan 2024\n"
        "She built Python pipelines for Kavya's team (https://github.com/kavya).\n"
    )
    res = score_candidate(jd, resume, "kavya_verma.txt", matcher, blind_mode=True)
    assert "kavya" not in res["preview_text"].lower()
    assert "kavya@example.com" not in res["preview_text"]
    assert "91234" not in res["preview_text"]
    assert "github.com" not in res["preview_text"]
    py_evidence = next(m["evidence_line"] for m in res["matched_skills"] if m["skill"] == "Python")
    assert "kavya" not in py_evidence.lower()
    assert " she " not in f" {py_evidence.lower()} "
