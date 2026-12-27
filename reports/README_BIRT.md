# Eclipse BIRT Reports & SQLite JDBC Setup

This folder contains two Eclipse BIRT report designs that read directly from the application's SQLite database (`data/screening.db`):

| Report File | Purpose | Parameter |
| --- | --- | --- |
| `candidate_ranking.rptdesign` | Ranked candidate table with 50/25/15/10 score breakdown, experience, matched/missing counts, category (info only), and average score footer. | `screening_id` (integer) |
| `skill_gap.rptdesign` | Two-part skill-gap report: (1) JD skill coverage % sorted lowest-first to spot gaps, and (2) per-candidate skill matrix with exact resume evidence lines. | `screening_id` (integer) |

---

## Prerequisites

1. **Java JDK 17 or 21** (OpenJDK works well).
2. **Eclipse BIRT Report Designer** (All-in-One package or Eclipse IDE with BIRT plugin):
   - https://download.eclipse.org/birt/downloads/
3. **Run at least one screening** in the FastAPI web app so `data/screening.db` exists and has a `screening_id` (visible on the **History** page).

---

## Step 1: Download the SQLite JDBC Driver

1. Download the latest `sqlite-jdbc-<version>.jar` (e.g., from Maven Central `org.xerial:sqlite-jdbc`):
   - https://repo1.maven.org/maven2/org/xerial/sqlite-jdbc/
2. Save the JAR into `reports/lib/sqlite-jdbc-<version>.jar` (this folder is git-ignored so JAR binaries aren't committed).
   - *(Optional)* Recent `sqlite-jdbc` versions also use `slf4j-api`. If BIRT logs `ClassNotFoundException: org.slf4j.LoggerFactory`, download `slf4j-api-1.7.36.jar` or `2.x` from Maven Central and register it alongside `sqlite-jdbc`.

---

## Step 2: Register the Driver in Eclipse BIRT

1. Open **Eclipse BIRT Report Designer**.
2. Create or open a BIRT Report Project pointing to this repo's `reports/` folder (or open the `.rptdesign` files directly via **File → Open File…**).
3. In **Data Explorer**, expand **Data Sources** and double-click **`SQLiteScreeningDB`**.
4. Click **Manage Drivers…**:
   - Click **Add…** and select your downloaded `sqlite-jdbc-<version>.jar`.
   - Click **OK**.
5. Set the connection fields:
   - **Driver Class:** `org.sqlite.JDBC`
   - **Database URL:**
     - Relative (when `reports/` is inside the repo root): `jdbc:sqlite:../data/screening.db`
     - Or absolute (most reliable):
       - Windows: `jdbc:sqlite:C:/path/to/Automated-Resume-Screening-NLP-BIRT/data/screening.db`
       - Linux/macOS: `jdbc:sqlite:/home/you/Automated-Resume-Screening-NLP-BIRT/data/screening.db`
   - **User Name / Password:** leave blank.
6. Click **Test Connection…** → confirm **Connection successful**.

---

## Step 3: Run & Export Reports

1. Open `candidate_ranking.rptdesign` or `skill_gap.rptdesign`.
2. Click **Run → View Report → As PDF** (or **As HTML**, **As XLSX**, or **In Web Viewer**).
3. When prompted for **`screening_id`**, enter the ID shown on the web app's **History** page (e.g., `1`).
4. Save exported PDF/HTML/XLSX files into `reports/` (they are already ignored by `.gitignore`).

---

## Troubleshooting

- **`No suitable driver found for jdbc:sqlite:...`** — Ensure `sqlite-jdbc-*.jar` is added in **Manage Drivers** and `Driver Class` is `org.sqlite.JDBC`.
- **`[SQLITE_ERROR] no such table: candidates`** — Double-check that `odaURL` points to the actual `data/screening.db` created by FastAPI (SQLite silently creates an empty file if given a wrong path!).
- **`ClassNotFoundException: org.slf4j.LoggerFactory`** — Add `slf4j-api-*.jar` in the same **Manage Drivers** dialog.
- **Empty report** — Verify your entered `screening_id` exists in the web app's **History** page.

> **Tip:** Both report designs are pure XML referencing the exact schema created by `backend/database.py`. If you modify the SQLite schema, update the `<xml-property name="queryText">` blocks accordingly.
