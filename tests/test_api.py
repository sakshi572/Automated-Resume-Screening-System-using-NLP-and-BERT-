"""API integration tests for validation, screening, history, details, delete, and CSV export."""

import io

from docx import Document
from reportlab.pdfgen import canvas


def _make_docx_bytes(lines: list[str]) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    return buf.getvalue()


def test_health_and_skills_endpoints(client) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["similarity"]["method"] == "tfidf-fallback"
    assert body["skills_count"] >= 30

    sr = client.get("/api/skills")
    assert sr.status_code == 200
    assert "Python" in sr.json()["skills"]


def test_rejects_unsupported_file_type_and_oversized_file(client) -> None:
    jd = "Looking for a Python FastAPI SQL developer with 2+ years of experience."

    r_bad = client.post(
        "/api/screen",
        data={"job_description": jd},
        files=[("files", ("malware.exe", b"MZ\x90\x00", "application/octet-stream"))],
    )
    assert r_bad.status_code == 400
    assert "unsupported file type" in r_bad.json()["detail"].lower()

    # Slightly over 5 MB limit
    too_big = b"a" * (5 * 1024 * 1024 + 10)
    r_big = client.post(
        "/api/screen",
        data={"job_description": jd},
        files=[("files", ("huge.txt", too_big, "text/plain"))],
    )
    assert r_big.status_code == 413
    assert "5 mb" in r_big.json()["detail"].lower()


def test_rejects_short_job_description(client) -> None:
    r = client.post(
        "/api/screen",
        data={"job_description": "too short"},
        files=[("files", ("cv.txt", b"Python developer", "text/plain"))],
    )
    assert r.status_code == 400
    assert "20 characters" in r.json()["detail"].lower()


def test_full_screening_flow_txt_docx_pdf_history_csv_delete(client) -> None:
    jd = (
        "Backend Engineer\n"
        "Requires 2+ years of experience in Python, FastAPI, SQL, Docker.\n"
        "AWS Certified Developer preferred."
    )
    txt_bytes = (
        "Priya Nair\n"
        "priya@example.com | +91 98765-43210\n"
        "Experience\n"
        "Backend Engineer | Jan 2022 - Jan 2025\n"
        "Built Python FastAPI microservices with SQL and Docker.\n"
        "Certifications\n"
        "AWS Certified Developer\n"
    ).encode("utf-8")

    docx_bytes = _make_docx_bytes(
        [
            "Rohan Deshmukh",
            "Experience",
            "Junior Developer | Jan 2023 - Dec 2023",
            "Worked with Python and SQL scripts.",
        ]
    )

    pdf_bytes = _make_pdf_bytes(
        [
            "Neha Kulkarni",
            "Experience",
            "Software Engineer | Jan 2022 - Dec 2024",
            "Used Python, FastAPI, and SQL for web APIs.",
        ]
    )

    r = client.post(
        "/api/screen",
        data={"job_description": jd, "blind_mode": "true", "title": "API Test Run"},
        files=[
            ("files", ("priya_nair.txt", txt_bytes, "text/plain")),
            ("files", ("rohan.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ("files", ("neha.pdf", pdf_bytes, "application/pdf")),
        ],
    )
    assert r.status_code == 201, r.text
    screening = r.json()
    sid = screening["id"]
    assert screening["blind_mode"] is True
    assert screening["candidate_count"] == 3
    assert screening["similarity_method"] == "tfidf-fallback"

    # Ranked descending by score
    scores = [c["total_score"] for c in screening["candidates"]]
    assert scores == sorted(scores, reverse=True)

    # Blind mode hides real names & emails
    for cand in screening["candidates"]:
        assert cand["display_name"].startswith("Candidate ")
        assert "priya" not in cand["preview_text"].lower()
        assert "priya@example.com" not in cand["preview_text"]

    # History list
    hr = client.get("/api/screenings")
    assert hr.status_code == 200
    assert any(item["id"] == sid for item in hr.json()["screenings"])

    # Candidate detail endpoint
    cid = screening["candidates"][0]["id"]
    cr = client.get(f"/api/candidates/{cid}")
    assert cr.status_code == 200
    assert cr.json()["id"] == cid
    assert len(cr.json()["matched_skills"]) >= 3

    # CSV export
    csv_r = client.get(f"/api/screenings/{sid}/export")
    assert csv_r.status_code == 200
    assert "text/csv" in csv_r.headers["content-type"]
    csv_text = csv_r.text
    assert "Total Score (/100)" in csv_text
    assert "Candidate 1" in csv_text
    assert "priya@example.com" not in csv_text

    # Delete screening cascades
    dr = client.delete(f"/api/screenings/{sid}")
    assert dr.status_code == 200
    assert dr.json()["deleted"] is True

    assert client.get(f"/api/screenings/{sid}").status_code == 404
    assert client.get(f"/api/candidates/{cid}").status_code == 404
