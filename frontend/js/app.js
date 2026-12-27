/* Client-side logic for Screen & Rank Resumes page */
(() => {
  const MAX_SIZE_BYTES = 5 * 1024 * 1024;
  const ALLOWED_EXT = [".pdf", ".docx", ".txt"];

  let selectedFiles = [];
  let currentScreening = null;

  // DOM references
  const engineBadge = document.getElementById("engineBadge");
  const categoryModelBadge = document.getElementById("categoryModelBadge");
  const errorBanner = document.getElementById("errorBanner");
  const errorText = document.getElementById("errorText");
  const closeErrorBtn = document.getElementById("closeErrorBtn");
  const warningBanner = document.getElementById("warningBanner");
  const warningText = document.getElementById("warningText");
  const closeWarningBtn = document.getElementById("closeWarningBtn");

  const screenForm = document.getElementById("screenForm");
  const titleInput = document.getElementById("screeningTitle");
  const jdInput = document.getElementById("jobDescription");
  const loadSampleBtn = document.getElementById("loadSampleBtn");
  const blindModeToggle = document.getElementById("blindMode");
  const clearFormBtn = document.getElementById("clearFormBtn");
  const submitBtn = document.getElementById("submitBtn");
  const submitSpinner = document.getElementById("submitSpinner");
  const submitLabel = document.getElementById("submitLabel");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const fileList = document.getElementById("fileList");

  const loadingState = document.getElementById("loadingState");
  const emptyState = document.getElementById("emptyState");
  const resultsSection = document.getElementById("resultsSection");

  const resTitle = document.getElementById("resTitle");
  const resMeta = document.getElementById("resMeta");
  const resMethodBadge = document.getElementById("resMethodBadge");
  const resBlindBadge = document.getElementById("resBlindBadge");
  const exportCsvBtn = document.getElementById("exportCsvBtn");

  const kpiCount = document.getElementById("kpiCount");
  const kpiTop = document.getElementById("kpiTop");
  const kpiAvg = document.getElementById("kpiAvg");
  const kpiReqs = document.getElementById("kpiReqs");
  const kpiReqsSub = document.getElementById("kpiReqsSub");

  const scoreChart = document.getElementById("scoreChart");
  const rankedTableBody = document.getElementById("rankedTableBody");
  const skillGapCard = document.getElementById("skillGapCard");
  const skillGapGrid = document.getElementById("skillGapGrid");

  const detailDrawer = document.getElementById("detailDrawer");
  const drawerTitle = document.getElementById("drawerTitle");
  const drawerSubtitle = document.getElementById("drawerSubtitle");
  const drawerBody = document.getElementById("drawerBody");
  const closeDrawerBtn = document.getElementById("closeDrawerBtn");

  // Helpers
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
  }

  function showWarning(msg) {
    warningText.textContent = msg;
    warningBanner.classList.remove("hidden");
  }

  function hideWarning() {
    warningBanner.classList.add("hidden");
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitSpinner.classList.toggle("hidden", !isLoading);
    submitLabel.textContent = isLoading ? "Screening…" : "Screen & Rank Resumes";
    loadingState.classList.toggle("hidden", !isLoading);
    if (isLoading) {
      emptyState.classList.add("hidden");
      resultsSection.classList.add("hidden");
    }
  }

  async function loadHealthStatus() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      const sim = data.similarity || {};
      if (sim.semantic_loaded) {
        engineBadge.textContent = "Embeddings: all-MiniLM-L6-v2";
        engineBadge.className = "engine-badge semantic";
        engineBadge.title = "Using pretrained sentence-transformers/all-MiniLM-L6-v2 with chunking.";
      } else {
        engineBadge.textContent = "Similarity: TF-IDF fallback";
        engineBadge.className = "engine-badge fallback";
        engineBadge.title = sim.fallback_reason || "Sentence-transformers unavailable.";
      }

      if (data.category_model_loaded) {
        categoryModelBadge.textContent = `Classifier: ${data.category_model_name || "loaded"}`;
        categoryModelBadge.className = "engine-badge semantic";
      } else {
        categoryModelBadge.textContent = "Classifier: not trained";
        categoryModelBadge.className = "engine-badge";
        categoryModelBadge.title = "Download Resume.csv from Kaggle and run ml/train.py to enable category labels.";
      }
    } catch {
      engineBadge.textContent = "API offline";
      engineBadge.className = "engine-badge fallback";
    }
  }

  // File handling with client-side validation
  function addFiles(incoming) {
    hideError();
    const rejected = [];
    for (const file of Array.from(incoming)) {
      const lower = file.name.toLowerCase();
      const validExt = ALLOWED_EXT.some((ext) => lower.endsWith(ext));
      if (!validExt) {
        rejected.push(`${file.name} (unsupported type — use PDF, DOCX, or TXT)`);
        continue;
      }
      if (file.size === 0) {
        rejected.push(`${file.name} (file is empty)`);
        continue;
      }
      if (file.size > MAX_SIZE_BYTES) {
        rejected.push(`${file.name} (${formatBytes(file.size)} exceeds 5 MB limit)`);
        continue;
      }
      const duplicate = selectedFiles.some((f) => f.name === file.name && f.size === file.size);
      if (!duplicate) {
        selectedFiles.push(file);
      }
    }
    if (rejected.length) {
      showError(`Skipped invalid file(s): ${rejected.join("; ")}`);
    }
    renderFileList();
  }

  function renderFileList() {
    fileList.innerHTML = "";
    selectedFiles.forEach((file, idx) => {
      const li = document.createElement("li");
      li.className = "file-item";
      li.innerHTML = `
        <div class="file-item-meta">
          <span class="file-name">${escapeHtml(file.name)}</span>
          <span class="file-size">${formatBytes(file.size)}</span>
        </div>
        <button type="button" class="file-remove" data-index="${idx}" aria-label="Remove ${escapeHtml(file.name)}">&times;</button>
      `;
      fileList.appendChild(li);
    });
  }

  // Render screening results
  function renderScreening(data) {
    currentScreening = data;
    emptyState.classList.add("hidden");
    resultsSection.classList.remove("hidden");

    const cands = data.candidates || [];
    resTitle.textContent = data.title || `Screening #${data.id}`;
    resMeta.textContent = `Screening #${data.id} · ${formatDate(data.created_at)} · ${cands.length} candidate(s)`;

    const isSemantic = (data.similarity_method || "").includes("MiniLM");
    resMethodBadge.textContent = isSemantic
      ? `Method: ${data.similarity_method}`
      : `Method: TF-IDF fallback`;
    resMethodBadge.className = isSemantic ? "badge badge-ok" : "badge badge-warn";
    resMethodBadge.title = data.similarity_note || "";

    resBlindBadge.classList.toggle("hidden", !data.blind_mode);
    exportCsvBtn.href = `/api/screenings/${data.id}/export`;

    const avg = cands.length
      ? cands.reduce((s, c) => s + Number(c.total_score || 0), 0) / cands.length
      : 0;
    const top = cands.length ? Number(cands[0].total_score || 0) : 0;

    kpiCount.textContent = String(cands.length);
    kpiTop.textContent = top.toFixed(1);
    kpiAvg.textContent = avg.toFixed(1);
    kpiReqs.textContent = String((data.jd_skills || []).length);
    kpiReqsSub.textContent = data.jd_required_years > 0
      ? `Skills · ${data.jd_required_years}+ yrs exp`
      : "Skills · No min yrs set";

    // Render stacked horizontal bar chart
    scoreChart.innerHTML = "";
    cands.forEach((cand) => {
      const s = cand.scores || {};
      const row = document.createElement("div");
      row.className = "chart-bar-row";
      row.setAttribute("role", "button");
      row.setAttribute("tabindex", "0");
      row.setAttribute("aria-label", `Inspect ${cand.display_name}, score ${cand.total_score}`);
      row.innerHTML = `
        <div class="chart-name">#${cand.rank} ${escapeHtml(cand.display_name)}</div>
        <div class="stacked-track" title="Skills: ${s.skills}/50 | Sim: ${s.similarity}/25 | Exp: ${s.experience}/15 | Certs: ${s.certifications}/10">
          <div class="stacked-seg" style="width:${s.skills}%;background:var(--c-skills)"></div>
          <div class="stacked-seg" style="width:${s.similarity}%;background:var(--c-similarity)"></div>
          <div class="stacked-seg" style="width:${s.experience}%;background:var(--c-experience)"></div>
          <div class="stacked-seg" style="width:${s.certifications}%;background:var(--c-certs)"></div>
        </div>
        <div class="chart-score">${Number(cand.total_score).toFixed(1)}</div>
      `;
      row.addEventListener("click", () => openDrawer(cand));
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openDrawer(cand);
        }
      });
      scoreChart.appendChild(row);
    });

    // Render ranked table
    rankedTableBody.innerHTML = "";
    cands.forEach((cand) => {
      const s = cand.scores || {};
      const tr = document.createElement("tr");
      const totalSkills = (cand.matched_skills_count || 0) + (cand.missing_skills_count || 0);
      const catBadge = cand.predicted_category
        ? `<span class="badge badge-neutral" title="Informational only — not scored">${escapeHtml(cand.predicted_category)}</span>`
        : `<span style="color:var(--text-muted);font-size:12px">Not trained</span>`;

      tr.innerHTML = `
        <td><span class="rank-pill ${cand.rank === 1 ? "rank-1" : ""}">${cand.rank}</span></td>
        <td>
          <strong>${escapeHtml(cand.display_name)}</strong>
          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(cand.original_filename)}</div>
        </td>
        <td class="score-cell">${Number(cand.total_score).toFixed(2)}</td>
        <td class="mono">${Number(s.skills).toFixed(1)}</td>
        <td class="mono">${Number(s.similarity).toFixed(1)}</td>
        <td class="mono">${Number(s.experience).toFixed(1)}</td>
        <td class="mono">${Number(s.certifications).toFixed(1)}</td>
        <td>
          <span class="badge badge-ok">${cand.matched_skills_count}/${totalSkills}</span>
          ${cand.missing_skills_count > 0 ? `<span class="badge badge-err">${cand.missing_skills_count} missing</span>` : ""}
        </td>
        <td>${Number(cand.experience_years).toFixed(1)} yrs</td>
        <td>${catBadge}</td>
        <td><button type="button" class="btn btn-secondary btn-sm">Details</button></td>
      `;
      tr.querySelector("button").addEventListener("click", () => openDrawer(cand));
      rankedTableBody.appendChild(tr);
    });

    // Render skill-gap summary
    const gaps = data.skill_gap || [];
    skillGapCard.classList.toggle("hidden", gaps.length === 0);
    skillGapGrid.innerHTML = "";
    gaps.forEach((g) => {
      const div = document.createElement("div");
      div.className = "gap-item";
      div.innerHTML = `
        <div class="gap-top">
          <span>${escapeHtml(g.skill)}</span>
          <span class="mono" style="color:var(--text-secondary)">${g.coverage_pct}%</span>
        </div>
        <div class="gap-bar"><div class="gap-bar-fill" style="width:${g.coverage_pct}%"></div></div>
        <div style="margin-top:4px;font-size:11.5px;color:var(--text-muted)">${g.matched} matched &middot; ${g.missing} missing</div>
      `;
      skillGapGrid.appendChild(div);
    });

    if (data.warnings && data.warnings.length > 0) {
      showWarning(`Some files were skipped: ${data.warnings.join(" | ")}`);
    } else {
      hideWarning();
    }
  }

  // Candidate Detail Drawer
  function openDrawer(cand) {
    const s = cand.scores || {};
    const ex = cand.explanations || {};
    const exp = cand.experience || {};

    drawerTitle.textContent = `#${cand.rank} ${cand.display_name} — ${Number(cand.total_score).toFixed(2)} / 100`;
    drawerSubtitle.textContent = `${cand.original_filename}${cand.blind_mode ? " · Blind Mode Redacted" : ""}`;

    const matchedHtml = (cand.matched_skills || []).length
      ? `<ul class="evidence-list">
          ${cand.matched_skills.map((m) => `
            <li class="evidence-item">
              <div class="evidence-head">
                <span>${escapeHtml(m.skill)} <small style="font-weight:400;opacity:0.85">(${escapeHtml(m.category)})</small></span>
                <span class="mono" style="font-size:11.5px">Line ${m.line_number}</span>
              </div>
              <p class="evidence-quote">${escapeHtml(m.evidence_line)}</p>
            </li>
          `).join("")}
        </ul>`
      : `<p style="color:var(--text-muted);font-size:13px">No JD skills matched.</p>`;

    const missingHtml = (cand.missing_skills || []).length
      ? `<div class="chip-wrap">${cand.missing_skills.map((m) => `<span class="badge badge-err">${escapeHtml(m.skill)}</span>`).join("")}</div>`
      : `<p style="color:var(--ok-text);font-size:13px">No missing JD skills!</p>`;

    const extraHtml = (cand.extra_skills || []).length
      ? `<div class="chip-wrap">${cand.extra_skills.map((m) => `<span class="badge badge-neutral">${escapeHtml(m.skill)}</span>`).join("")}</div>`
      : `<p style="color:var(--text-muted);font-size:13px">None detected.</p>`;

    const certsHtml = (cand.certifications || []).length
      ? `<ul class="evidence-list">
          ${cand.certifications.map((c) => `
            <li class="evidence-item">
              <div class="evidence-head">
                <span>${escapeHtml(c.certification)}</span>
                <span class="mono" style="font-size:11.5px">Line ${c.line_number || "-"}</span>
              </div>
              <p class="evidence-quote">${escapeHtml(c.evidence_line || "")}</p>
            </li>
          `).join("")}
        </ul>`
      : `<p style="color:var(--text-muted);font-size:13px">No certifications detected.</p>`;

    const missingCertsHtml = (cand.missing_certifications || []).length
      ? `<div style="margin-top:8px"><strong style="font-size:12px;color:var(--text-muted)">Missing JD certifications:</strong><div class="chip-wrap" style="margin-top:4px">${cand.missing_certifications.map((c) => `<span class="badge badge-err">${escapeHtml(c)}</span>`).join("")}</div></div>`
      : "";

    const mergedRangesHtml = (exp.merged_ranges || []).length
      ? `<div class="chip-wrap" style="margin-bottom:8px">${exp.merged_ranges.map((r) => `<span class="badge badge-info">${escapeHtml(r.start)} → ${escapeHtml(r.end)} (${r.months} mo)</span>`).join("")}</div>`
      : `<p style="color:var(--text-muted);font-size:13px;margin:0 0 6px">No work date ranges detected.</p>`;

    const rawRangesHtml = (exp.raw_ranges || []).length
      ? `<ul style="margin:6px 0 0;padding-left:18px;font-size:12.5px;color:var(--text-secondary)">
          ${exp.raw_ranges.map((r) => `<li><strong>${escapeHtml(r.raw)}</strong> — ${escapeHtml(r.line)}</li>`).join("")}
        </ul>`
      : "";

    const catInfo = cand.predicted_category
      ? `<span class="badge badge-info">${escapeHtml(cand.predicted_category)}${cand.category_confidence ? ` (${(cand.category_confidence * 100).toFixed(0)}%)` : ""}</span>`
      : `<span class="badge badge-neutral">Not trained yet</span>`;

    drawerBody.innerHTML = `
      <div class="drawer-section">
        <h3>Score Breakdown (Total: ${Number(cand.total_score).toFixed(2)} / 100)</h3>
        <div class="breakdown-grid">
          <div class="breakdown-box">
            <div class="breakdown-box-top"><span>Skills</span><span style="color:var(--c-skills)">${Number(s.skills).toFixed(2)} / 50</span></div>
            <p>${escapeHtml(ex.skills || "")}</p>
          </div>
          <div class="breakdown-box">
            <div class="breakdown-box-top"><span>Similarity</span><span style="color:var(--c-similarity)">${Number(s.similarity).toFixed(2)} / 25</span></div>
            <p>${escapeHtml(ex.similarity || "")}</p>
          </div>
          <div class="breakdown-box">
            <div class="breakdown-box-top"><span>Experience</span><span style="color:var(--c-experience)">${Number(s.experience).toFixed(2)} / 15</span></div>
            <p>${escapeHtml(ex.experience || "")}</p>
          </div>
          <div class="breakdown-box">
            <div class="breakdown-box-top"><span>Certifications</span><span style="color:var(--c-certs)">${Number(s.certifications).toFixed(2)} / 10</span></div>
            <p>${escapeHtml(ex.certifications || "")}</p>
          </div>
        </div>
      </div>

      <div class="drawer-section">
        <h3>Predicted Category (Not Scored)</h3>
        <p style="margin:0;font-size:13px;color:var(--text-secondary)">
          ${catInfo} &nbsp;Shown strictly for recruiter context — does not affect the 100-point ranking score.
        </p>
      </div>

      <div class="drawer-section">
        <h3>Matched Skills &amp; Evidence (${(cand.matched_skills || []).length})</h3>
        ${matchedHtml}
      </div>

      <div class="drawer-section">
        <h3>Missing JD Skills (${(cand.missing_skills || []).length})</h3>
        ${missingHtml}
      </div>

      <div class="drawer-section">
        <h3>Additional Skills Found (${(cand.extra_skills || []).length})</h3>
        ${extraHtml}
      </div>

      <div class="drawer-section">
        <h3>Certifications (${(cand.certifications || []).length})</h3>
        ${certsHtml}
        ${missingCertsHtml}
      </div>

      <div class="drawer-section">
        <h3>Work Experience Timeline (${Number(cand.experience_years).toFixed(2)} yrs / ${exp.total_months || 0} unique months)</h3>
        ${mergedRangesHtml}
        <p style="margin:0;font-size:12px;color:var(--text-muted)">
          Overlapping months are merged automatically. Education lines ignored: <strong>${exp.ignored_education_lines || 0}</strong>.
        </p>
        ${rawRangesHtml}
      </div>

      <div class="drawer-section" style="margin-bottom:0">
        <h3>Resume Text Preview ${cand.blind_mode ? "(Blind-Mode Redacted)" : ""}</h3>
        <div class="preview-box">${escapeHtml(cand.preview_text || "")}</div>
      </div>
    `;

    detailDrawer.classList.remove("hidden");
  }

  function closeDrawer() {
    detailDrawer.classList.add("hidden");
  }

  // Event listeners
  closeErrorBtn.addEventListener("click", hideError);
  closeWarningBtn.addEventListener("click", hideWarning);
  closeDrawerBtn.addEventListener("click", closeDrawer);
  detailDrawer.addEventListener("click", (e) => {
    if (e.target === detailDrawer) closeDrawer();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !detailDrawer.classList.contains("hidden")) {
      closeDrawer();
    }
  });

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length) {
      addFiles(e.dataTransfer.files);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length) {
      addFiles(fileInput.files);
      fileInput.value = "";
    }
  });

  fileList.addEventListener("click", (e) => {
    const btn = e.target.closest(".file-remove");
    if (!btn) return;
    const idx = Number(btn.getAttribute("data-index"));
    selectedFiles.splice(idx, 1);
    renderFileList();
  });

  loadSampleBtn.addEventListener("click", async () => {
    hideError();
    try {
      const res = await fetch("/api/sample-jd");
      if (!res.ok) throw new Error("Sample JD not found.");
      const data = await res.json();
      titleInput.value = data.title || "Sample Screening";
      jdInput.value = data.job_description || "";
    } catch (err) {
      showError(err.message || "Could not load sample job description.");
    }
  });

  clearFormBtn.addEventListener("click", () => {
    titleInput.value = "";
    jdInput.value = "";
    selectedFiles = [];
    blindModeToggle.checked = false;
    renderFileList();
    hideError();
    hideWarning();
    resultsSection.classList.add("hidden");
    emptyState.classList.remove("hidden");
  });

  screenForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    hideWarning();

    const jd = jdInput.value.trim();
    if (jd.length < 20) {
      showError("Please enter a job description of at least 20 characters.");
      jdInput.focus();
      return;
    }
    if (selectedFiles.length === 0) {
      showError("Please upload at least one resume (PDF, DOCX, or TXT).");
      return;
    }

    const fd = new FormData();
    fd.append("job_description", jd);
    fd.append("blind_mode", blindModeToggle.checked ? "true" : "false");
    if (titleInput.value.trim()) {
      fd.append("title", titleInput.value.trim());
    }
    selectedFiles.forEach((f) => fd.append("files", f, f.name));

    setLoading(true);
    try {
      const res = await fetch("/api/screen", { method: "POST", body: fd });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(payload.detail || `Screening failed (HTTP ${res.status}).`);
      }
      renderScreening(payload);
      resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(err.message || "Network error while screening resumes.");
      if (currentScreening) {
        resultsSection.classList.remove("hidden");
      } else {
        emptyState.classList.remove("hidden");
      }
    } finally {
      setLoading(false);
    }
  });

  // Check if opening a saved screening from History (?screening_id=...)
  async function loadFromQueryParam() {
    const params = new URLSearchParams(window.location.search);
    const sid = params.get("screening_id");
    if (!sid) return;

    setLoading(true);
    try {
      const res = await fetch(`/api/screenings/${encodeURIComponent(sid)}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Could not load screening #${sid}.`);
      }
      const data = await res.json();
      titleInput.value = data.title || "";
      jdInput.value = data.job_description || "";
      blindModeToggle.checked = Boolean(data.blind_mode);
      renderScreening(data);
    } catch (err) {
      showError(err.message || "Failed to load saved screening.");
      emptyState.classList.remove("hidden");
    } finally {
      setLoading(false);
    }
  }

  loadHealthStatus();
  loadFromQueryParam();
})();
