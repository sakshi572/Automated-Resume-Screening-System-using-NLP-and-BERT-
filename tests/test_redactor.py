"""Tests for blind-mode PII and gender-indicator redaction."""

from backend.redactor import detect_candidate_name, redact_text


def test_detect_candidate_name_from_header() -> None:
    text = (
        "Priya Nair\n"
        "priya.nair@example.com | +91 98765-43210\n"
        "Summary\n"
        "Backend engineer specializing in Python and SQL.\n"
    )
    assert detect_candidate_name(text, "resume_01.pdf") == "Priya Nair"


def test_redact_text_hides_name_contacts_links_and_gender() -> None:
    raw = (
        "Ananya Sharma\n"
        "Email: ananya.sharma@example.com | Phone: +91 98765-43210\n"
        "LinkedIn: https://linkedin.com/in/ananya-sharma\n"
        "GitHub: github.com/ananya-dev\n"
        "Gender: Female\n"
        "Summary: She led backend microservices and mentored her junior team.\n"
        "Ms. Ananya built Python FastAPI services from 2021-2024.\n"
    )
    redacted = redact_text(raw, candidate_name="Ananya Sharma", filename="ananya_sharma_cv.pdf")

    assert "ananya" not in redacted.lower()
    assert "sharma" not in redacted.lower()
    assert "ananya.sharma@example.com" not in redacted
    assert "98765" not in redacted
    assert "linkedin.com/in/ananya-sharma" not in redacted
    assert "github.com/ananya-dev" not in redacted
    assert "female" not in redacted.lower()
    assert " she " not in f" {redacted.lower()} "
    assert " her " not in f" {redacted.lower()} "
    assert "ms." not in redacted.lower()

    # Important: technical content and work year range must remain intact!
    assert "Python" in redacted
    assert "FastAPI" in redacted
    assert "2021-2024" in redacted
