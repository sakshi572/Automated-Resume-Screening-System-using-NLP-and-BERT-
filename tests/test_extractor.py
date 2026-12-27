"""Tests for skill, certification, and work experience extraction."""

from datetime import date

from backend.extractor import (
    extract_certifications,
    extract_experience,
    extract_jd_requirements,
    extract_skills,
    merge_month_intervals,
)


def test_extract_skills_synonyms_and_symbols() -> None:
    text = (
        "Proficient in C++, C#, ASP.NET Core, and NodeJS.\n"
        "Built RESTful APIs using Fast API and Postgres.\n"
        "Strong foundation in JavaScript and Google Cloud Platform."
    )
    skills = extract_skills(text)
    assert "C++" in skills
    assert "C#" in skills
    assert ".NET" in skills
    assert "Node.js" in skills
    assert "REST API" in skills
    assert "FastAPI" in skills
    assert "PostgreSQL" in skills
    assert "JavaScript" in skills
    assert "GCP" in skills

    # False-positive guards
    assert "C" not in skills, "C should not falsely match C++ or C#"
    assert "Java" not in skills, "Java should not falsely match JavaScript"
    assert "Go" not in skills, "Go should not falsely match Google"

    # Evidence line checks
    assert "C++" in skills["C++"]["evidence_line"]
    assert "Postgres" in skills["PostgreSQL"]["evidence_line"]


def test_extract_skills_no_false_go_or_r() -> None:
    text = "I want to go ahead and review the resume regularly with our team."
    skills = extract_skills(text)
    assert "Go" not in skills
    assert "R" not in skills


def test_extract_certifications_catalog_and_section() -> None:
    text = (
        "Education\n"
        "B.Tech in Computer Engineering, Mumbai University (2019 - 2023)\n"
        "Certifications\n"
        "- AWS Certified Solutions Architect (2024)\n"
        "- TensorFlow Developer Certificate\n"
        "- Certified Ethical Hacker (CEH)\n"
    )
    certs = extract_certifications(text)
    assert "AWS Certified Solutions Architect" in certs
    assert "TensorFlow Developer Certificate" in certs
    assert any("Ethical Hacker" in k for k in certs)
    # Must not treat B.Tech degree as a certification
    assert not any("b.tech" in k.lower() for k in certs)


def test_merge_month_intervals_no_double_counting() -> None:
    # Jan 2021 (24252) to Dec 2021 (24263), and Jun 2021 (24257) to Jun 2022 (24269)
    merged = merge_month_intervals([(2021 * 12 + 0, 2021 * 12 + 11), (2021 * 12 + 5, 2022 * 12 + 5)])
    assert len(merged) == 1
    assert merged[0] == (2021 * 12 + 0, 2022 * 12 + 5)
    total_months = merged[0][1] - merged[0][0] + 1
    assert total_months == 18


def test_extract_experience_excludes_education_and_merges_overlaps() -> None:
    text = (
        "Work Experience\n"
        "Software Engineer, Alpha Corp | Jan 2021 - Dec 2022\n"
        "Freelance Consultant, Beta LLC | Jun 2022 - Jun 2023\n"
        "Education\n"
        "B.Tech in Computer Engineering | Aug 2016 - May 2020\n"
    )
    exp = extract_experience(text, today=date(2026, 12, 1))
    # Jan 2021 to Jun 2023 inclusive = 30 months (2.5 years)
    # Overlap Jun-Dec 2022 (7 months) must NOT be counted twice!
    # Education 2016-2020 must NOT be counted at all!
    assert exp["total_months"] == 30
    assert exp["total_years"] == 2.5
    assert len(exp["merged_ranges"]) == 1
    assert exp["ignored_education_lines"] >= 1


def test_extract_jd_requirements() -> None:
    jd = (
        "Looking for a Backend Engineer with 3+ years of experience in Python, FastAPI, "
        "SQL, Docker, and C++. AWS Certified Developer preferred."
    )
    req = extract_jd_requirements(jd)
    assert req["required_years"] == 3.0
    assert {"Python", "FastAPI", "SQL", "Docker", "C++"}.issubset(set(req["skills"]))
    assert "AWS Certified Developer" in req["certifications"]
