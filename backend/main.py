"""FastAPI application serving both the REST API and static frontend.

Key design decisions:
- Pretrained embedding model (all-MiniLM-L6-v2) and optional category model
  (models/category.joblib) are loaded ONCE inside the lifespan hook.
- Strictly validates uploaded resumes: PDF, DOCX, TXT only, max 5 MB each.
- Clear JSON error messages for invalid requests, unsupported files, oversized
  uploads, empty job descriptions, and missing records.
- Safe CSV export escapes potential spreadsheet formula prefixes.
"""

from __future__ import annotations

import csv
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.classifier import CategoryClassifier
from backend.config import (
    DB_PATH,
    FRONTEND_DIR,
    MAX_FILE_SIZE_BYTES,
    MAX_FILES_PER_SCREENING,
    SAMPLES_DIR,
    SKILLS_FILE,
)
from backend.database import (
    delete_screening,
    get_candidate_by_id,
    get_screening_by_id,
    init_db,
    list_screenings,
    save_screening,
)
from backend.extractor import extract_jd_requirements, load_skills_catalog
from backend.matcher import SemanticMatcher
from backend.parser import ResumeParseError, parse_resume_bytes
from backend.scorer import score_candidate


def _csv_safe(value: Any) -> Any:
    """Prevent CSV formula injection in Excel/LibreOffice."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def _derive_screening_title(job_description: str, explicit_title: str | None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:120]
    first_line = next(
        (ln.strip() for ln in job_description.splitlines() if ln.strip()),
        "Untitled Screening",
    )
    return first_line[:80]


def create_app(
    *,
    db_path: Path = DB_PATH,
    force_tfidf: bool | None = None,
    auto_load_models: bool = True,
) -> FastAPI:
    """App factory so pytest can inject an isolated temp SQLite database."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(db_path)
        env_tfidf = os.getenv("FORCE_TFIDF", "").lower() in {"1", "true", "yes"}
        use_tfidf = env_tfidf if force_tfidf is None else force_tfidf

        application.state.db_path = db_path
        application.state.catalog = load_skills_catalog(SKILLS_FILE)
        application.state.matcher = SemanticMatcher(
            auto_load=auto_load_models,
            force_tfidf=use_tfidf,
        )
        application.state.classifier = CategoryClassifier(auto_load=auto_load_models)
        yield

    app = FastAPI(
        title="Automated Resume Screening (NLP + BIRT)",
        description=(
            "AI-powered resume screening with skill/certification/experience extraction, "
            "semantic matching, blind mode, explainable 100-point scoring, and BIRT reporting."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Serve static CSS/JS assets if frontend folder exists
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    # ---- HTML Pages ----

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/history", include_in_schema=False)
    async def serve_history() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "history.html")

    # ---- API Endpoints ----

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        matcher: SemanticMatcher = app.state.matcher
        classifier: CategoryClassifier = app.state.classifier
        return {
            "status": "ok",
            "similarity": matcher.status(),
            "category_model_loaded": classifier.is_loaded,
            "category_model_name": classifier.model_name,
            "skills_count": len(app.state.catalog.get("skills", {})),
            "certifications_count": len(app.state.catalog.get("certifications", {})),
            "max_file_size_mb": MAX_FILE_SIZE_BYTES / (1024 * 1024),
        }

    @app.get("/api/sample-jd")
    async def get_sample_jd() -> dict[str, str]:
        jd_path = SAMPLES_DIR / "sample_job_description.txt"
        if not jd_path.exists():
            raise HTTPException(status_code=404, detail="Sample job description not found.")
        return {
            "title": "Backend & ML Engineer (Sample)",
            "job_description": jd_path.read_text(encoding="utf-8"),
        }

    @app.get("/api/skills")
    async def get_skills_catalog() -> dict[str, Any]:
        return app.state.catalog

    @app.get("/api/model/metrics")
    async def get_model_metrics() -> dict[str, Any]:
        classifier: CategoryClassifier = app.state.classifier
        return classifier.get_metrics()

    @app.post("/api/screen")
    async def screen_resumes(
        job_description: str = Form(...),
        blind_mode: bool = Form(False),
        title: str | None = Form(None),
        files: list[UploadFile] = File(...),
    ) -> JSONResponse:
        jd_text = (job_description or "").strip()
        if len(jd_text) < 20:
            raise HTTPException(
                status_code=400,
                detail="Please provide a job description of at least 20 characters.",
            )

        if not files:
            raise HTTPException(
                status_code=400,
                detail="Please upload at least one resume file (PDF, DOCX, or TXT).",
            )

        if len(files) > MAX_FILES_PER_SCREENING:
            raise HTTPException(
                status_code=400,
                detail=f"You can screen up to {MAX_FILES_PER_SCREENING} resumes per batch.",
            )

        matcher: SemanticMatcher = app.state.matcher
        classifier: CategoryClassifier = app.state.classifier
        catalog: dict[str, Any] = app.state.catalog

        jd_requirements = extract_jd_requirements(jd_text, catalog=catalog)
        scored: list[dict[str, Any]] = []
        file_errors: list[str] = []

        for upload in files:
            filename = upload.filename or "unnamed"
            # Read at most MAX + 1 bytes to reject oversized uploads promptly
            content = await upload.read(MAX_FILE_SIZE_BYTES + 1)
            await upload.close()

            try:
                resume_text = parse_resume_bytes(filename, content)
            except ResumeParseError as exc:
                if exc.status_code == 413 and len(files) == 1:
                    raise HTTPException(status_code=413, detail=str(exc))
                file_errors.append(str(exc))
                continue

            # Informational category prediction (NEVER affects the score!)
            pred = classifier.predict(resume_text)
            result = score_candidate(
                job_description=jd_text,
                resume_text=resume_text,
                filename=filename,
                matcher=matcher,
                catalog=catalog,
                jd_requirements=jd_requirements,
                blind_mode=blind_mode,
                predicted_category=pred["category"],
                category_confidence=pred["confidence"],
            )
            scored.append(result)

        if not scored:
            detail_msg = (
                "No valid resumes could be processed. " + " ".join(file_errors)
                if file_errors
                else "No valid resumes could be processed."
            )
            status_code = 413 if any("exceeds the 5 MB limit" in e for e in file_errors) else 400
            raise HTTPException(status_code=status_code, detail=detail_msg)

        # Deterministic ranking: total score desc, skills score desc, experience desc
        scored.sort(
            key=lambda c: (
                -c["total_score"],
                -c["scores"]["skills"],
                -c["experience"]["total_years"],
                c["original_filename"].lower(),
            )
        )

        # Record the actual method used for this screening
        used_method = scored[0]["similarity_method"]
        used_note = scored[0]["similarity_note"]
        screening_title = _derive_screening_title(jd_text, title)

        saved = save_screening(
            title=screening_title,
            job_description=jd_text,
            jd_requirements=jd_requirements,
            blind_mode=blind_mode,
            similarity_method=used_method,
            similarity_note=used_note,
            ranked_candidates=scored,
            db_path=app.state.db_path,
        )
        saved["warnings"] = file_errors
        return JSONResponse(status_code=201, content=saved)

    @app.get("/api/screenings")
    async def api_list_screenings() -> dict[str, Any]:
        items = list_screenings(db_path=app.state.db_path)
        return {"screenings": items, "count": len(items)}

    @app.get("/api/screenings/{screening_id}")
    async def api_get_screening(screening_id: int) -> dict[str, Any]:
        record = get_screening_by_id(screening_id, db_path=app.state.db_path)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Screening #{screening_id} not found.")
        return record

    @app.get("/api/candidates/{candidate_id}")
    async def api_get_candidate(candidate_id: int) -> dict[str, Any]:
        record = get_candidate_by_id(candidate_id, db_path=app.state.db_path)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Candidate #{candidate_id} not found.")
        return record

    @app.delete("/api/screenings/{screening_id}")
    async def api_delete_screening(screening_id: int) -> dict[str, Any]:
        deleted = delete_screening(screening_id, db_path=app.state.db_path)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Screening #{screening_id} not found.")
        return {"deleted": True, "id": screening_id}

    @app.get("/api/screenings/{screening_id}/export")
    async def api_export_csv(screening_id: int) -> Response:
        record = get_screening_by_id(screening_id, db_path=app.state.db_path)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Screening #{screening_id} not found.")

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "Rank",
                "Candidate",
                "File",
                "Total Score (/100)",
                "Skills (/50)",
                "Similarity (/25)",
                "Experience (/15)",
                "Certifications (/10)",
                "Experience Years",
                "Matched Skills",
                "Missing Skills",
                "Certifications Found",
                "Predicted Category (Not Scored)",
                "Similarity Method",
                "Blind Mode",
            ]
        )

        for cand in record["candidates"]:
            matched_str = "; ".join(m["skill"] for m in cand["matched_skills"])
            missing_str = "; ".join(m["skill"] for m in cand["missing_skills"])
            certs_str = "; ".join(c["certification"] for c in cand["certifications"])
            writer.writerow(
                [
                    cand["rank"],
                    _csv_safe(cand["display_name"]),
                    _csv_safe(cand["original_filename"]),
                    cand["total_score"],
                    cand["scores"]["skills"],
                    cand["scores"]["similarity"],
                    cand["scores"]["experience"],
                    cand["scores"]["certifications"],
                    cand["experience_years"],
                    _csv_safe(matched_str),
                    _csv_safe(missing_str),
                    _csv_safe(certs_str),
                    _csv_safe(cand["predicted_category"] or "Not trained"),
                    record["similarity_method"],
                    "Yes" if record["blind_mode"] else "No",
                ]
            )

        csv_bytes = buffer.getvalue().encode("utf-8-sig")
        filename = f"screening_{screening_id}_results.csv"
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app


app = create_app()
