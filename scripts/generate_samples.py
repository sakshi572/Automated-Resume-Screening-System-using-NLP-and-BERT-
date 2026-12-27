"""Generate fictional sample resumes (PDF, DOCX, TXT), sample JD, and manual ranking.

All names, emails, phones, companies, and links are 100% fictional.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import SAMPLES_DIR

SAMPLE_JD = """Backend & NLP Software Engineer (Sample Role)

We are hiring a Backend & NLP Software Engineer with 3+ years of experience building scalable REST APIs and applied machine learning services.

Required Skills:
- Strong programming in Python and SQL (PostgreSQL or SQLite preferred)
- Backend frameworks: FastAPI, REST API design
- Containerization and DevOps: Docker, CI/CD, Git, Linux
- Applied NLP and ML: scikit-learn, NLP, pandas
- Automated testing with pytest

Preferred Certifications:
- AWS Certified Developer
- TensorFlow Developer Certificate

Responsibilities:
- Build, test, and deploy production FastAPI microservices using Docker and CI/CD pipelines.
- Implement NLP text extraction and semantic similarity workflows backed by SQL databases.
- Collaborate in Agile teams with clear code reviews and unit tests.
"""

RESUMES: list[dict] = [
    {
        "filename": "priya_nair_backend_ml.pdf",
        "format": "pdf",
        "expected_manual_rank": 1,
        "text": """Priya Nair
Email: priya.nair@example.com | Phone: +91 98765-43210
LinkedIn: https://linkedin.com/in/priya-nair-demo | GitHub: https://github.com/priyanair-demo

Summary
Senior Backend & NLP Engineer. She designs production Python APIs and applied ML pipelines and mentors her peers.

Work Experience
Senior Backend Engineer, Kaveri Cloud Labs | Jan 2023 - Dec 2026
- Architected FastAPI REST API microservices deployed with Docker and CI/CD on AWS.
- Built NLP classification pipelines using Python, scikit-learn, and pandas backed by PostgreSQL.
- Maintained 92% automated test coverage using pytest, Git, and Linux tooling.

Software Engineer, Deccan Data Systems | Jan 2022 - Dec 2022
- Developed SQL ETL workflows and RESTful APIs in Python inside an Agile team.

Education
B.Tech in Computer Engineering, Sample Institute of Technology | Aug 2017 - May 2021

Certifications
- AWS Certified Developer (2024)
- TensorFlow Developer Certificate (2023)
""",
    },
    {
        "filename": "rohan_deshmukh_backend.docx",
        "format": "docx",
        "expected_manual_rank": 2,
        "text": """Rohan Deshmukh
Email: rohan.d@example.com | Phone: +91 98220-11223
GitHub: https://github.com/rohandeshmukh-demo

Summary
Backend software engineer with experience building cloud services. He enjoys clean API architecture and testing.

Work Experience
Backend Engineer, Sahyadri Tech Pvt Ltd | Jun 2023 - Jun 2026
- Built high-throughput REST API services in Python and FastAPI using PostgreSQL and SQLite.
- Containerized microservices with Docker and automated builds via CI/CD on Linux servers.
- Wrote comprehensive pytest unit tests and managed releases with Git.

Part-time Backend Consultant, Orbit Web Studio | Jan 2023 - Dec 2023
- Overlapping freelance role building SQL reports and Python automation scripts.

Education
B.E. in Information Technology, Example College of Engineering | Jul 2018 - Jun 2022

Certifications
- AWS Certified Developer (2025)
""",
    },
    {
        "filename": "ananya_sharma_fullstack.txt",
        "format": "txt",
        "expected_manual_rank": 3,
        "text": """Ananya Sharma
Email: ananya.sharma@example.com | Phone: +91 91234-56789
Portfolio: https://ananya-demo.example.com | Gender: Female

Summary
Full-stack developer focused on Python web services and modern JavaScript interfaces. She thrives in Agile product teams.

Work Experience
Software Engineer, Vindhya Apps | Jan 2024 - Jun 2026
- Developed web APIs with Python, Flask, and SQL (MySQL) alongside React frontends.
- Containerized staging environments with Docker and collaborated via Git and Agile sprints.
- Explored introductory pandas scripts for analytics exports.

Education
B.Tech in Computer Science, Fictional National University | Aug 2019 - May 2023

Certifications
- AWS Certified Cloud Practitioner (2024)
""",
    },
    {
        "filename": "vikram_patel_cpp_systems.pdf",
        "format": "pdf",
        "expected_manual_rank": 4,
        "text": """Vikram Patel
Email: vikram.patel@example.com | Phone: +91 97654-32109
LinkedIn: https://linkedin.com/in/vikram-patel-demo

Summary
Systems programmer specializing in C++, C#, and .NET backend performance. He builds reliable Linux services.

Work Experience
Systems Engineer, Narmada Embedded Systems | Jan 2023 - Jun 2026
- Engineered low-latency C++ networking daemons on Linux with Docker deployment.
- Built internal tooling using C#, .NET, and SQL Server databases.
- Managed CI/CD pipelines and source control with Git.

Education
B.Tech in Electronics & Computer Engineering, Demo Tech University | Aug 2018 - May 2022

Certifications
- Docker Certified Associate (2024)
""",
    },
    {
        "filename": "neha_kulkarni_data_intern.docx",
        "format": "docx",
        "expected_manual_rank": 5,
        "text": """Neha Kulkarni
Email: neha.k@example.com | Phone: +91 99887-76655
GitHub: https://github.com/nehakulkarni-demo

Summary
Computer Engineering graduate passionate about NLP and machine learning. She completed academic ML projects using Python.

Work Experience
Data Science Intern, Godavari Analytics | Jan 2025 - Jun 2025
- Preprocessed text datasets in Python with pandas and trained scikit-learn baseline classifiers.
- Stored experiment metrics in SQLite and collaborated using Git.

Projects
- Resume Parser Prototype (2024): Built NLP extraction scripts in Python.

Education
B.Tech in Computer Engineering, Sample Engineering College | Aug 2021 - May 2025

Certifications
- TensorFlow Developer Certificate (2025)
""",
    },
    {
        "filename": "siddharth_rao_marketing.txt",
        "format": "txt",
        "expected_manual_rank": 6,
        "text": """Siddharth Rao
Email: siddharth.rao@example.com | Phone: +91 90001-22334
LinkedIn: https://linkedin.com/in/siddharth-rao-demo

Summary
Digital marketing analyst with 3 years of campaign optimization experience. He focuses on ROI reporting and audience growth.

Work Experience
Marketing Analyst, Malabar Retail Group | Jan 2023 - Dec 2025
- Built weekly campaign performance dashboards in Tableau and Microsoft Excel.
- Coordinated SEO, paid media, and content calendars across regional teams.

Education
BBA in Marketing, Example Business School | Jul 2019 - May 2022

Certifications
- Google Data Analytics Certificate (2023)
""",
    },
]


def write_pdf(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    _, height = letter
    y = height - 48
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            y -= 8
            continue
        # Wrap long lines so pdfplumber reads clean full sentences
        font_name = "Helvetica-Bold" if line in {
            "Summary", "Work Experience", "Education", "Certifications", "Projects"
        } else "Helvetica"
        font_size = 10.5 if font_name == "Helvetica-Bold" else 9.5
        c.setFont(font_name, font_size)

        import textwrap
        chunks = textwrap.wrap(line, width=90, break_long_words=False, break_on_hyphens=False) or [line]
        for ch in chunks:
            if y < 48:
                c.showPage()
                y = height - 48
                c.setFont(font_name, font_size)
            c.drawString(48, y, ch)
            y -= 14
    c.save()


def write_docx(path: Path, text: str) -> None:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))


def generate_all(output_dir: Path = SAMPLES_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jd_path = output_dir / "sample_job_description.txt"
    jd_path.write_text(SAMPLE_JD, encoding="utf-8")

    manual_ranking = {
        "note": (
            "Fictional baseline manual ranking for scripts/compare_rankings.py. "
            "Edit the 'manual_rank' values to reflect your own judgment."
        ),
        "job_description_file": "sample_job_description.txt",
        "candidates": [],
    }

    for item in RESUMES:
        out_path = output_dir / item["filename"]
        fmt = item["format"]
        if fmt == "pdf":
            write_pdf(out_path, item["text"])
        elif fmt == "docx":
            write_docx(out_path, item["text"])
        else:
            out_path.write_text(item["text"], encoding="utf-8")

        manual_ranking["candidates"].append(
            {
                "filename": item["filename"],
                "manual_rank": item["expected_manual_rank"],
            }
        )
        print(f"Created {out_path}")

    mr_path = output_dir / "manual_ranking.json"
    mr_path.write_text(json.dumps(manual_ranking, indent=2), encoding="utf-8")
    print(f"Created {jd_path}")
    print(f"Created {mr_path}")


if __name__ == "__main__":
    generate_all()
