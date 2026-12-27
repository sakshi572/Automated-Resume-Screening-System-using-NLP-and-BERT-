/* Client-side logic for Past Screenings History page */
(() => {
  let allScreenings = [];

  const engineBadge = document.getElementById("engineBadge");
  const errorBanner = document.getElementById("errorBanner");
  const errorText = document.getElementById("errorText");
  const closeErrorBtn = document.getElementById("closeErrorBtn");
  const searchInput = document.getElementById("searchInput");
  const refreshBtn = document.getElementById("refreshBtn");
  const loadingState = document.getElementById("loadingState");
  const emptyState = document.getElementById("emptyState");
  const tableWrap = document.getElementById("tableWrap");
  const historyBody = document.getElementById("historyBody");

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDate(iso) {
    if (!iso) return "-";
    return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      const sim = data.similarity || {};
      engineBadge.textContent = sim.semantic_loaded
        ? "Embeddings: all-MiniLM-L6-v2"
        : "Similarity: TF-IDF fallback";
      engineBadge.className = sim.semantic_loaded ? "engine-badge semantic" : "engine-badge fallback";
    } catch {
      engineBadge.textContent = "API offline";
      engineBadge.className = "engine-badge fallback";
    }
  }

  function renderRows(items) {
    if (items.length === 0) {
      tableWrap.classList.add("hidden");
      emptyState.classList.remove("hidden");
      return;
    }

    emptyState.classList.add("hidden");
    tableWrap.classList.remove("hidden");
    historyBody.innerHTML = "";

    items.forEach((item) => {
      const isSemantic = (item.similarity_method || "").includes("MiniLM");
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">#${item.id}</td>
        <td><strong>${escapeHtml(item.title)}</strong></td>
        <td style="white-space:nowrap;color:var(--text-secondary)">${formatDate(item.created_at)}</td>
        <td>${item.candidate_count}</td>
        <td class="mono"><strong>${Number(item.top_score).toFixed(1)}</strong></td>
        <td class="mono">${Number(item.avg_score).toFixed(1)}</td>
        <td><span class="badge ${isSemantic ? "badge-ok" : "badge-warn"}">${isSemantic ? "MiniLM-L6-v2" : "TF-IDF"}</span></td>
        <td>${item.blind_mode ? `<span class="badge badge-warn">Blind</span>` : `<span class="badge badge-neutral">Standard</span>`}</td>
        <td>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <a class="btn btn-secondary btn-sm" href="/?screening_id=${item.id}">View</a>
            <a class="btn btn-secondary btn-sm" href="/api/screenings/${item.id}/export" download>CSV</a>
            <button type="button" class="btn btn-danger btn-sm" data-delete="${item.id}">Delete</button>
          </div>
        </td>
      `;
      historyBody.appendChild(tr);
    });
  }

  function applyFilter() {
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {
      renderRows(allScreenings);
      return;
    }
    const filtered = allScreenings.filter(
      (s) =>
        (s.title || "").toLowerCase().includes(q) ||
        (s.similarity_method || "").toLowerCase().includes(q) ||
        String(s.id).includes(q)
    );
    renderRows(filtered);
  }

  async function fetchHistory() {
    hideError();
    loadingState.classList.remove("hidden");
    tableWrap.classList.add("hidden");
    emptyState.classList.add("hidden");
    try {
      const res = await fetch("/api/screenings");
      if (!res.ok) throw new Error(`Failed to fetch history (HTTP ${res.status}).`);
      const data = await res.json();
      allScreenings = data.screenings || [];
      applyFilter();
    } catch (err) {
      showError(err.message || "Could not load screening history.");
      emptyState.classList.remove("hidden");
    } finally {
      loadingState.classList.add("hidden");
    }
  }

  historyBody.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-delete]");
    if (!btn) return;
    const id = btn.getAttribute("data-delete");
    if (!confirm(`Delete screening #${id} and all its candidate records?`)) return;

    btn.disabled = true;
    try {
      const res = await fetch(`/api/screenings/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Failed to delete screening #${id}.`);
      }
      allScreenings = allScreenings.filter((s) => String(s.id) !== String(id));
      applyFilter();
    } catch (err) {
      showError(err.message || "Delete failed.");
      btn.disabled = false;
    }
  });

  searchInput.addEventListener("input", applyFilter);
  refreshBtn.addEventListener("click", fetchHistory);
  closeErrorBtn.addEventListener("click", hideError);

  loadHealth();
  fetchHistory();
})();
