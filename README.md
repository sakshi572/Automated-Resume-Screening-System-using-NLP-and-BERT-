# Automated-Resume-Screening-NLP-BIRT

An explainable, student-friendly **AI-powered resume screening system** built with Python, FastAPI, SQLite, NLP (`scikit-learn` + `sentence-transformers/all-MiniLM-L6-v2`), HTML/CSS/JavaScript, and **Eclipse BIRT** reporting.

Every candidate receives a transparent **100-point score** broken down into **Skills (50)**, **Semantic Similarity (25)**, **Experience (15)**, and **Certifications (10)** — with exact resume line evidence for every matched skill and an optional **Blind Mode** that masks name, contacts, links, and gendered language.

---

## Features

- **Multi-format parsing (`backend/parser.py`)** — Accepts `.pdf` (`pdfplumber`), `.docx` (`python-docx`, including tables), and `.txt` up to **5 MB** per file with clear error responses.
- **Editable skill & certification catalog (`backend/skills.json`)** — Add/edit skills, synonyms, and certifications without modifying Python code. Boundary-safe matching handles tricky terms like `C++`, `C#`, `.NET`, `Node.js`, `Go`, and `R`.
- **Smart work-experience extraction (`backend/extractor.py`)** — Parses work date ranges, **ignores education sections and degree lines**, and **merges overlapping month intervals** so concurrent roles are never double-counted.
- **Semantic matching with fallback (`backend/matcher.py`)** — Uses pretrained `sentence-transformers/all-MiniLM-L6-v2` with overlapping word chunking (`180` words, `40` overlap). Falls back gracefully to TF-IDF cosine similarity if unavailable and always displays which method was used.
- **Blind mode (`backend/redactor.py`)** — Redacts candidate name, emails, phone numbers, URLs/social handles, and gendered pronouns/honorifics **before** similarity matching and evidence extraction.
- **Explainable 100-point scoring (`backend/scorer.py`)** — Skills **50** + Similarity **25** + Experience **15** + Certifications **10**. The optional predicted category classifier is **informational only and never affects the score**.
- **Category classification ML pipeline (`ml/`)** — Cleans Kaggle's `Resume.csv` (preserving `C++`/`C#`), compares **Logistic Regression**, **Linear SVM**, and **Multinomial Naive Bayes** via leak-free `Pipeline` cross-validation, evaluates the best model **once** on the held-out test set, and saves `models/category.joblib`, `models/metrics.json`, and `models/confusion_matrix.png`.
- **Responsive web UI (`frontend/`)** — Job description box, drag-and-drop upload, blind-mode switch, stacked score chart, ranked candidate table, skill-gap summary, slide-over candidate detail drawer, and history page with CSV export and delete.
- **Eclipse BIRT reports (`reports/`)** — Ready-to-open `candidate_ranking.rptdesign` and `skill_gap.rptdesign` templates querying SQLite (`data/screening.db`).

---

## Architecture Diagram

```mermaid
flowchart LR
    U["Recruiter Browser (HTML/CSS/JS)"] --> API["FastAPI Backend (backend/main.py)"]
    API --> P["Parser (PDF/DOCX/TXT <= 5 MB)"]
    P --> R["Blind-Mode Redactor (optional)"]
    R --> E["Extractor (skills.json, Certs, Merged Dates)"]
    R --> M["Matcher (all-MiniLM-L6-v2 / TF-IDF fallback)"]
    P --> C["Category Classifier (models/category.joblib, info only)"]
    E --> S["Explainable Scorer (50/25/15/10)"]
    M --> S
    S --> DB[("SQLite (data/screening.db)")]
    C --> DB
    DB --> CSV["CSV Export API"]
    DB --> BIRT["Eclipse BIRT (.rptdesign via SQLite JDBC)"]
    K["Kaggle Resume.csv (user-provided)"] --> ML["ml/preprocess.py -> ml/train.py"]
    ML --> C
```

---

## Folder Structure

```text
Automated-Resume-Screening-NLP-BIRT/
├── backend/
│   ├── config.py           # Paths, 5 MB limit, 50/25/15/10 weights
│   ├── skills.json         # Editable skills, synonyms & certifications
│   ├── parser.py           # PDF/DOCX/TXT validation & extraction
│   ├── redactor.py         # Blind-mode PII & gender redaction
│   ├── extractor.py        # Skills, certs & non-overlapping experience
│   ├── matcher.py          # Chunked MiniLM embeddings + TF-IDF fallback
│   ├── classifier.py       # Optional category.joblib loader
│   ├── scorer.py           # Explainable 100-point scoring engine
│   ├── database.py         # Normalized SQLite schema & CRUD
│   └── main.py             # FastAPI server & static file serving
├── frontend/
│   ├── index.html          # Screening workspace UI
│   ├── history.html        # Past screenings history page
│   ├── css/styles.css      # Responsive design system
│   └── js/                 # app.js & history.js
├── ml/
│   ├── preprocess.py       # Clean Kaggle Resume.csv (keeps C++, C#)
│   ├── train.py            # Stratified split, CV comparison, single test eval
│   └── evaluate.py         # Re-evaluate saved category.joblib
├── models/                 # Git-ignored (category.joblib, metrics.json, CM PNG)
├── data/
│   ├── raw/                # Git-ignored Resume.csv from Kaggle
│   ├── processed/          # Git-ignored cleaned CSV
│   └── samples/            # 6 fictional resumes (PDF/DOCX/TXT), JD, manual_ranking.json
├── reports/
│   ├── candidate_ranking.rptdesign
│   ├── skill_gap.rptdesign
│   └── README_BIRT.md      # SQLite JDBC + Eclipse BIRT setup guide
├── scripts/
│   ├── generate_samples.py # Regenerate fictional demo resumes
│   └── compare_rankings.py # Spearman rho, Kendall tau & Top-K overlap
├── tests/                  # pytest suite (ML, extractor, redactor, scorer, API)
├── docs/screenshots/       # Add your app & BIRT screenshots here
├── requirements.txt
└── .gitignore
```

---

## Setup & Installation

```bash
cd Automated-Resume-Screening-NLP-BIRT
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Optional CPU-only PyTorch tip:** On Linux without a GPU, installing PyTorch from the CPU index saves disk space:
> `pip install --extra-index-url https://download.pytorch.org/whl/cpu torch sentence-transformers`

---

## Run Commands

### 1. Start the Web App

```bash
uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000** (or **http://127.0.0.1:8000/history** for past screenings).

- Click **Load sample JD**, drag the fictional resumes from `data/samples/`, toggle **Blind Mode** if desired, and click **Screen & Rank Resumes**.
- To test the TF-IDF fallback explicitly: `FORCE_TFIDF=1 uvicorn backend.main:app --reload`.

### 2. Run the Automated Tests

```bash
pytest -v
```

### 3. Compare System Ranking vs Manual Ranking

```bash
python scripts/compare_rankings.py
# Or compare TF-IDF fallback mode:
python scripts/compare_rankings.py --tfidf
```

Sample output observed on the fictional `data/samples/` resumes with `all-MiniLM-L6-v2` (edit `data/samples/manual_ranking.json` with your own ranking):
- **Spearman's rho:** `0.9429` (`p = 0.0048`)
- **Kendall's tau:** `0.8667` (`p = 0.0167`)
- **Top-3 overlap:** `3 / 3`

### 4. Train the Optional Category Classifier (Kaggle Dataset Required)

`data/raw/Resume.csv` is **not committed** and was not present during setup, so no fake metrics are included here.

1. Download the Kaggle **Resume Dataset** by `snehaanbhawal`:
   https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
2. Place `Resume.csv` (columns `Resume_str`, `Category`) into `data/raw/Resume.csv`.
3. Run:

```bash
python ml/preprocess.py
python ml/train.py
python ml/evaluate.py --save-plot
```

Outputs saved to `models/` (git-ignored):
- `models/category.joblib`
- `models/metrics.json` (real CV comparison + single held-out test set metrics)
- `models/confusion_matrix.png`

Restart FastAPI afterward to load the trained model.

### 5. Generate Eclipse BIRT Reports

See [`reports/README_BIRT.md`](reports/README_BIRT.md) for downloading `sqlite-jdbc`, configuring `SQLiteScreeningDB`, and exporting `candidate_ranking.rptdesign` and `skill_gap.rptdesign` to PDF/HTML/XLSX.

---

## Screenshots

Add screenshots of your running project inside `docs/screenshots/` before submission:

- `docs/screenshots/screening_workspace.png` — Main screening page with ranked table & score chart
- `docs/screenshots/candidate_drawer.png` — Candidate details drawer with line-by-line evidence
- `docs/screenshots/blind_mode.png` — Blind Mode masking PII & gendered words
- `docs/screenshots/history_page.png` — Screening history with CSV export
- `docs/screenshots/birt_ranking_report.png` — Eclipse BIRT Candidate Ranking PDF output
- `docs/screenshots/birt_skill_gap_report.png` — Eclipse BIRT Skill-Gap PDF output

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Engine status, similarity method, classifier status |
| `GET` | `/api/sample-jd` | Returns `data/samples/sample_job_description.txt` |
| `GET` | `/api/skills` | Returns editable `backend/skills.json` |
| `GET` | `/api/model/metrics` | Returns `models/metrics.json` (or `trained: false`) |
| `POST` | `/api/screen` | Screen uploaded PDF/DOCX/TXT (≤ 5 MB each) with `job_description`, `blind_mode`, optional `title` |
| `GET` | `/api/screenings` | List past screenings from SQLite |
| `GET` | `/api/screenings/{id}` | Full screening details, candidates, and skill gap |
| `GET` | `/api/candidates/{id}` | Single candidate detail view |
| `DELETE` | `/api/screenings/{id}` | Delete a screening and cascade child records |
| `GET` | `/api/screenings/{id}/export` | Download CSV summary (formula-injection safe) |

---

## Limitations

1. **Scanned PDFs are not OCR'd** — Image-only PDFs return a clear error asking for text-based PDF, DOCX, or TXT.
2. **Rule-based extraction depends on `skills.json`** — Unlisted niche technologies won't count toward the 50-point Skills score (though semantic similarity still captures them!).
3. **Date-range parsing handles common formats** — Unusual formats (e.g., `"Summer '22"`) or resumes without section headers may need minor tuning.
4. **Best-effort blind mode** — Regex-based redaction hides emails, phones, links, common gendered words, and detected header names, but unusual names mentioned inside body prose could slip through.
5. **Category model is optional & informational** — Requires downloading the Kaggle dataset separately; it never alters candidate scores.
6. **Dataset & model hygiene** — `.gitignore` excludes `data/raw/`, `data/processed/`, `models/*`, `*.db`, and real resumes outside `data/samples/`.
