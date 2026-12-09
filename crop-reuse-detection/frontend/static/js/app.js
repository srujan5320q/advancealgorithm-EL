/* AgriVerify Forensics — Interactive Frontend Controller */

const PAGE_META = {
  dashboard: {
    title: "Overview",
    subtitle: "Crop-insurance photograph reuse telemetry across multi-stage retrieval, geometric verification, and claim clustering",
  },
  search: {
    title: "Image Investigation",
    subtitle: "Upload claim photographs, configure ANN backend & verification budget policy, and compare retrieved candidates",
  },
  matches: {
    title: "Match Queue",
    subtitle: "Filterable multi-stage verification log with perceptual hashing, 14-tile SSCD, RANSAC geometry, and calibrated scores",
  },
  graph: {
    title: "Claim Network",
    subtitle: "Interactive Union-Find provisional & robust clusters with Tarjan fragile-bridge detection",
  },
  benchmarks: {
    title: "ANN & Benchmarks",
    subtitle: "Real agricultural benchmark (Copydays + IFPRI Eyes on the Ground + PlantDoc) and E1–E6 experimental suite",
  },
  inspect: {
    title: "Evidence Review",
    subtitle: "Side-by-side forensics, before/after slider, RANSAC keypoint correspondence, and calibrated log-odds explanation",
  },
  presentation: {
    title: "Presentation Mode",
    subtitle: "Guided sequential showcase of controlled real-image reuse, splicing, hard-negative rejection, and claim clustering",
  },
};

const PIPELINE_STAGES = [
  {
    text: "Stage 0 — Computes SHA-256 digests and extracts optional EXIF camera/timestamp metadata; treats metadata strictly as supporting context.",
    param: "SHA-256 + EXIF parser",
  },
  {
    text: "Stage 1 — Extracts 64-bit dHash & pHash and queries a triangle-inequality BK-Tree for sub-millisecond near-exact hash filtering.",
    param: "64-bit dHash / pHash + BK-Tree",
  },
  {
    text: "Stage 2 — Encodes 512-d L2-normalized Meta AI SSCD representations globally and across 5 (2×2) or 14 (2×2 + 3×3) multi-scale spatial tiles.",
    param: "sscd_disc_mixup · 512-d · 14 tiles",
  },
  {
    text: "Stage 3 — Retrieves top-K global and tile candidates using Exact FlatIP, Custom Hyperplane LSH, Custom HNSW, FAISS HNSW, or FAISS IVF-PQ.",
    param: "Unified BaseVectorIndex",
  },
  {
    text: "Stage 4 — Performs ORB & SIFT descriptor matching with Lowe's ratio test and RANSAC homography estimation, enforcing spatial spread & convex hull sanity.",
    param: "Min 15 inliers · Spread ≥ 0.12 · Hull ≥ 0.04",
  },
  {
    text: "Stage 5 — Combines 14 multi-stage signals in a Platt-calibrated logistic regression model; never verifies reuse from embedding similarity alone.",
    param: "Calibrated Evidence Fusion + P0/P1/P2 Budget",
  },
  {
    text: "Stage 6 — Suppresses benign same-farmer/plot/season repeats and builds Provisional vs Robust claim clusters via Union-Find and Tarjan bridges.",
    param: "Union-Find + O(V+E) Tarjan Bridges",
  },
];

const CHART_COLORS = {
  cyan: "#22d3ee",
  emerald: "#10b981",
  amber: "#f59e0b",
  rose: "#f43f5e",
  slate: "#64748b",
  violet: "#a78bfa",
  grid: "rgba(148, 163, 184, 0.10)",
  tick: "#94a3b8",
};

const state = {
  charts: {},
  dashboardCache: null,
  overviewChartMode: "activity",
  matchesCache: [],
  matchCategory: "ALL",
  matchesLayout: "cards",
  presSlides: [],
  presClusterEdges: [],
  presIndex: 0,
  graphData: null,
  graphMode: "provisional",
  graphViewMode: "canvas",
  highlightedClusterId: null,
  graphViewBox: { x: 0, y: 0, w: 860, h: 540 },
  benchmarkMode: "real",
  realBenchCache: null,
  suiteBenchCache: null,
  currentInspectMatchId: null,
  compareMode: "side",
  zoom: { scale: 1, tx: 0, ty: 0 },
  reducedMotion: window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches,
};

/* ---------------- Chart.js Dark Theme Defaults ---------------- */
if (window.Chart) {
  Chart.defaults.color = CHART_COLORS.tick;
  Chart.defaults.borderColor = CHART_COLORS.grid;
  Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
  Chart.defaults.font.size = 11.5;
  Chart.defaults.animation = false;
  Chart.defaults.transitions.resize = { animation: { duration: 0 } };
  Chart.defaults.plugins.legend.labels.boxWidth = 10;
  Chart.defaults.plugins.legend.labels.padding = 14;
  Chart.defaults.plugins.tooltip.backgroundColor = "rgba(10, 15, 26, 0.96)";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(148, 163, 184, 0.28)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
}

function shortClaimLabel(id) {
  return String(id || "").replace(/^CLM_/, "");
}

function formatUtcShort(ts) {
  if (!ts) return "";
  return String(ts).slice(0, 16).replace("T", " ") + " UTC";
}

function formatExtraContext(obj) {
  if (!obj || typeof obj !== "object") return "-";
  const parts = Object.entries(obj)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`);
  return parts.length ? parts.join(" · ") : "-";
}

/* ---------------- Utilities ---------------- */
function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(digits);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusBadgeHtml(status, benignSuppressed = false) {
  let cls = "badge-candidate";
  if (status === "VERIFIED REUSE") cls = "badge-verified";
  else if (status === "WEAK EVIDENCE") cls = "badge-weak";
  else if (status === "REJECTED") cls = "badge-rejected";
  let html = `<span class="badge ${cls}">${escapeHtml(status)}</span>`;
  if (benignSuppressed) {
    html += ` <span class="badge badge-benign">BENIGN SUPPRESSED</span>`;
  }
  return html;
}

function showToast(message, kind = "info") {
  const stack = document.getElementById("toast-stack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 200ms ease";
    setTimeout(() => el.remove(), 220);
  }, 4200);
}

function animateCounter(el, targetVal) {
  if (!el) return;
  const end = Number(targetVal);
  if (Number.isNaN(end)) {
    el.textContent = "-";
    return;
  }
  if (state.reducedMotion) {
    el.textContent = end.toLocaleString();
    return;
  }
  const start = Number(el.dataset.val || 0);
  el.dataset.val = String(end);
  const dur = 480;
  const t0 = performance.now();
  function step(now) {
    const p = Math.min(1, (now - t0) / dur);
    const eased = 1 - Math.pow(1 - p, 3);
    const cur = Math.round(start + (end - start) * eased);
    el.textContent = cur.toLocaleString();
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function destroyChart(key) {
  if (state.charts[key]) {
    state.charts[key].destroy();
    delete state.charts[key];
  }
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

/* ---------------- Scroll Reveal Controller ---------------- */
let revealObserver = null;
function observeReveals() {
  const targets = document.querySelectorAll(".page.active .reveal-section");
  if (state.reducedMotion || !("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("is-visible"));
    return;
  }
  if (!revealObserver) {
    revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.06 }
    );
  }
  targets.forEach((el) => {
    if (!el.classList.contains("is-visible")) {
      revealObserver.observe(el);
    }
  });
}

/* ---------------- Navigation ---------------- */
function switchPage(pageId) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageId));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageId}`));
  const meta = PAGE_META[pageId] || PAGE_META.dashboard;
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-subtitle").textContent = meta.subtitle;

  document.getElementById("app-sidebar").classList.remove("open");
  document.getElementById("sidebar-backdrop")?.classList.add("hidden");
  window.scrollTo({ top: 0, behavior: state.reducedMotion ? "auto" : "smooth" });
  requestAnimationFrame(observeReveals);

  if (pageId === "dashboard") loadDashboard();
  else if (pageId === "search") loadIndexedImagesForSelect();
  else if (pageId === "matches") loadMatches();
  else if (pageId === "graph") loadGraph();
  else if (pageId === "benchmarks") loadBenchmarks();
  else if (pageId === "presentation") loadPresentation();
}

/* ---------------- PAGE 1: OVERVIEW DASHBOARD ---------------- */
async function loadDashboard() {
  try {
    const data = await apiJson("/api/dashboard");
    state.dashboardCache = data;
    const m = data.metrics || {};

    animateCounter(document.getElementById("kpi-images"), m.total_indexed_images ?? 0);
    animateCounter(document.getElementById("kpi-claims"), m.total_claims ?? 0);
    animateCounter(document.getElementById("kpi-candidates"), m.total_candidate_matches ?? 0);
    animateCounter(document.getElementById("kpi-verified"), m.verified_reuse_relationships ?? 0);
    animateCounter(document.getElementById("kpi-pending"), m.pending_reviews ?? 0);

    const totalCases = (m.verified_reuse_relationships || 0) + (m.weak_evidence_cases || 0) + (m.rejected_cases || 0);
    document.getElementById("nav-badge-matches").textContent = totalCases;
    document.getElementById("nav-badge-clusters").textContent = m.provisional_clusters ?? 0;

    const mi = data.model_info || {};
    const modelLabel = mi.is_sscd ? `${mi.model_name} · ${mi.embedding_dim}-d` : `Fallback (${mi.model_name})`;
    document.getElementById("sidebar-model-text").textContent = modelLabel;
    document.getElementById("sidebar-model-dot").className = mi.is_sscd ? "status-dot" : "status-dot warn";
    document.getElementById("model-badge").textContent = modelLabel;
    document.getElementById("hero-status-text").textContent =
      `Pipeline active · ${modelLabel} · ${m.total_indexed_images || 0} indexed photos · ${m.robust_clusters || 0} robust clusters`;

    renderOverviewChart();
    renderRecentInvestigations(data.recent_verifications || []);
  } catch (err) {
    showToast(`Failed to load dashboard: ${err.message}`, "error");
  }
}

function renderOverviewChart() {
  const data = state.dashboardCache;
  if (!data) return;
  const ctx = document.getElementById("chart-overview-main");
  destroyChart("overviewMain");

  if (state.overviewChartMode === "outcomes") {
    const m = data.metrics || {};
    state.charts.overviewMain = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["Verified Reuse", "Weak Evidence", "Rejected", "Benign Suppressed"],
        datasets: [
          {
            data: [
              m.verified_reuse_relationships || 0,
              m.weak_evidence_cases || 0,
              m.rejected_cases || 0,
              m.benign_repeats_suppressed || 0,
            ],
            backgroundColor: [CHART_COLORS.emerald, CHART_COLORS.amber, CHART_COLORS.rose, CHART_COLORS.slate],
            borderColor: "#0f1624",
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: { legend: { position: "bottom" } },
      },
    });
    return;
  }

  // Activity chart: Calibrated Probability + RANSAC Inliers across recent investigations
  const recent = [...(data.recent_verifications || [])].reverse();
  if (recent.length === 0) {
    state.charts.overviewMain = new Chart(ctx, {
      type: "bar",
      data: { labels: ["No investigations yet"], datasets: [{ label: "Calibrated Prob", data: [0], backgroundColor: CHART_COLORS.cyan }] },
      options: { responsive: true, maintainAspectRatio: false },
    });
    return;
  }

  state.charts.overviewMain = new Chart(ctx, {
    type: "bar",
    data: {
      labels: recent.map((r) => `${shortClaimLabel(r.query_claim_id || r.query_image_id)} → ${shortClaimLabel(r.candidate_claim_id || r.candidate_image_id)}`),
      datasets: [
        {
          label: "Calibrated Reuse Probability",
          data: recent.map((r) => Number(r.calibrated_probability || 0)),
          backgroundColor: recent.map((r) =>
            r.status === "VERIFIED REUSE"
              ? "rgba(16, 185, 129, 0.78)"
              : r.status === "WEAK EVIDENCE"
              ? "rgba(245, 158, 11, 0.78)"
              : "rgba(244, 63, 94, 0.55)"
          ),
          borderRadius: 4,
          yAxisID: "y",
        },
        {
          type: "line",
          label: "Global SSCD Cosine Sim",
          data: recent.map((r) => Number(r.global_similarity || 0)),
          borderColor: CHART_COLORS.cyan,
          backgroundColor: CHART_COLORS.cyan,
          tension: 0.25,
          pointRadius: 3.5,
          yAxisID: "y",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false } },
        y: { min: 0, max: 1.05, title: { display: true, text: "Probability / Similarity" } },
      },
      plugins: {
        legend: { position: "bottom" },
        tooltip: {
          callbacks: {
            afterBody: (items) => {
              const idx = items[0]?.dataIndex;
              if (idx === undefined) return "";
              const r = recent[idx];
              return `Status: ${r.status}\nRANSAC Inliers: ${r.ransac_inliers ?? "-"} | Latency: ${fmtNum(r.total_latency_ms, 1)} ms`;
            },
          },
        },
      },
    },
  });
}

function renderRecentInvestigations(rows) {
  const feed = document.getElementById("recent-investigations-feed");
  feed.innerHTML = "";
  if (!rows || rows.length === 0) {
    feed.innerHTML = `<div class="inspector-box muted">No investigations recorded yet. Submit a photograph in Image Investigation to start.</div>`;
    return;
  }

  rows.forEach((r) => {
    const thumbUrl = r.query_image_url || `/api/images/${encodeURIComponent(r.query_image_id)}/file`;
    const row = document.createElement("div");
    row.className = "recent-row";
    row.tabIndex = 0;
    row.innerHTML = `
      <img class="thumb-sm" src="${thumbUrl}" alt="Query thumbnail" loading="lazy" />
      <div class="recent-meta">
        <div class="recent-claims">${escapeHtml(r.query_claim_id || r.query_image_id)} → ${escapeHtml(r.candidate_claim_id || r.candidate_image_id)}</div>
        <div class="recent-sub mono">Inliers: ${r.ransac_inliers ?? "-"} · Sim: ${fmtNum(r.global_similarity, 3)} · ${formatUtcShort(r.created_at)}</div>
      </div>
      <div class="recent-right">
        ${statusBadgeHtml(r.status, !!r.is_benign_repeat_suppressed)}
        <span class="mono subtle" style="font-size:11px;">p=${fmtNum(r.calibrated_probability, 3)}</span>
      </div>
    `;
    row.addEventListener("click", () => openInspection(r.match_id));
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openInspection(r.match_id);
      }
    });
    feed.appendChild(row);
  });
}

function setupPipelineFlow() {
  document.querySelectorAll("#pipeline-stages .stage-node").forEach((node) => {
    node.addEventListener("click", () => {
      document.querySelectorAll("#pipeline-stages .stage-node").forEach((n) => n.classList.remove("selected"));
      node.classList.add("selected");
      const info = PIPELINE_STAGES[Number(node.dataset.stage)] || PIPELINE_STAGES[0];
      document.getElementById("pipeline-detail-text").textContent = info.text;
      document.getElementById("pipeline-detail-param").textContent = info.param;
    });
  });
}

/* ---------------- PAGE 2: IMAGE INVESTIGATION ---------------- */
async function loadIndexedImagesForSelect() {
  try {
    const data = await apiJson("/api/images?limit=250");
    const sel = document.getElementById("existing-image-select");
    const curVal = sel.value;
    sel.innerHTML = "";
    (data.images || []).forEach((img) => {
      const opt = document.createElement("option");
      opt.value = img.image_id;
      opt.textContent = `${img.claim_id || img.image_id} — ${img.filename} (${img.transform_type})`;
      sel.appendChild(opt);
    });
    if (curVal && Array.from(sel.options).some((o) => o.value === curVal)) {
      sel.value = curVal;
    }
  } catch (err) {
    showToast(`Failed to load indexed images: ${err.message}`, "error");
  }
}

function setQueryStagePreview(srcUrl, filename, dimsText = "-", badgeText = "Active") {
  const img = document.getElementById("upload-preview");
  const placeholder = document.getElementById("query-preview-placeholder");
  document.getElementById("query-preview-name").textContent = filename || "Selected Image";
  document.getElementById("query-preview-dims").textContent = dimsText;
  document.getElementById("query-stage-badge").textContent = badgeText;

  if (srcUrl) {
    img.src = srcUrl;
    img.classList.remove("hidden");
    placeholder.classList.add("hidden");
    img.onload = () => {
      if (dimsText === "-" && img.naturalWidth) {
        document.getElementById("query-preview-dims").textContent = `${img.naturalWidth}×${img.naturalHeight}px`;
      }
    };
  } else {
    img.classList.add("hidden");
    placeholder.classList.remove("hidden");
  }
}

function showSearchStatus(msg, kind = "info") {
  const el = document.getElementById("search-status-banner");
  el.textContent = msg;
  el.className = `status-banner ${kind}`;
  el.classList.remove("hidden");
}

function setSearchProgress(pct) {
  const wrap = document.getElementById("search-progress-wrap");
  const bar = document.getElementById("search-progress-bar");
  if (pct === null) {
    wrap.classList.add("hidden");
    bar.style.width = "0%";
    return;
  }
  wrap.classList.remove("hidden");
  bar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function renderSearchOutput(res) {
  const mini = document.getElementById("search-summary-metrics");
  mini.classList.remove("hidden");
  mini.innerHTML = `
    <div class="mini-stat"><span>Candidates</span><strong>${res.total_candidates_retrieved}</strong></div>
    <div class="mini-stat"><span>RANSAC Calls</span><strong>${res.ransac_calls}</strong></div>
    <div class="mini-stat"><span>Retrieval</span><strong>${res.retrieval_latency_ms} ms</strong></div>
    <div class="mini-stat"><span>Total Time</span><strong>${res.total_latency_ms} ms</strong></div>
  `;

  document.getElementById("query-run-notes").innerHTML = `
    <div><strong>Search Run:</strong> <span class="mono">${escapeHtml(res.search_run_id)}</span></div>
    <div style="margin-top:4px;"><strong>Configuration:</strong> <span class="mono">${escapeHtml(res.ann_backend)} · ${escapeHtml(res.policy)} (K=${res.candidate_k}) · ${res.tile_count} tiles</span></div>
    <div style="margin-top:4px;" class="muted">Retrieval Latency: ${res.retrieval_latency_ms} ms · Verification Latency: ${res.verification_latency_ms} ms</div>
  `;

  if (res.query_image_id) {
    setQueryStagePreview(
      `/api/images/${encodeURIComponent(res.query_image_id)}/file`,
      res.query_claim_id || res.query_image_id,
      `${res.tile_count} tiles`,
      `${(res.results || []).length} verified/checked`
    );
  }

  const container = document.getElementById("search-results-container");
  container.innerHTML = "";
  const results = res.results || [];
  document.getElementById("candidate-gallery-count").textContent = `${results.length} candidate${results.length === 1 ? "" : "s"}`;

  if (results.length === 0) {
    container.innerHTML = `<div class="inspector-box muted">No candidates cleared the retrieval &amp; verification budget for this query.</div>`;
    return;
  }

  results.forEach((m) => {
    const simPct = Math.max(0, Math.min(100, Math.round(Number(m.best_tile_similarity || m.global_similarity || 0) * 100)));
    const candUrl = `/api/images/${encodeURIComponent(m.candidate_image_id)}/file`;
    const card = document.createElement("div");
    card.className = "candidate-card";
    card.innerHTML = `
      <img class="candidate-thumb" src="${candUrl}" alt="Candidate thumbnail" loading="lazy" />
      <div style="min-width:0;display:flex;flex-direction:column;gap:6px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div class="mono" style="font-weight:600;color:var(--text-primary);">
            ${escapeHtml(m.candidate_claim_id || m.candidate_image_id)}
            <span class="subtle" style="font-weight:400;">(${escapeHtml(m.candidate_filename || "")})</span>
          </div>
          <div>${statusBadgeHtml(m.status, !!m.is_benign_repeat_suppressed)}</div>
        </div>
        <div class="meta-strip mono" style="font-size:11.5px;">
          <span>Prob: <strong>${fmtNum(m.calibrated_probability, 3)}</strong></span>
          <span>SSCD Global: <strong>${fmtNum(m.global_similarity, 3)}</strong></span>
          <span>Best Tile: <strong>${fmtNum(m.best_tile_similarity, 3)}</strong> (${m.tile_votes} votes)</span>
          <span>Inliers: <strong>${m.ransac_inliers}</strong> (${fmtNum(m.inlier_ratio, 2)})</span>
          <span>Via: <strong>${escapeHtml((m.retrieval_sources || []).join("+") || "ann")}</strong></span>
        </div>
        <div class="sim-bar-track" title="Best tile cosine similarity ${simPct}%">
          <div class="sim-bar-fill" style="width:${simPct}%"></div>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <span class="subtle" style="font-size:11.5px;">${escapeHtml(m.decision_notes || "")}</span>
          <button class="btn btn-secondary btn-sm btn-inspect-match">Inspect Pair &amp; Slider →</button>
        </div>
      </div>
    `;
    card.querySelector(".btn-inspect-match").addEventListener("click", () => openInspection(m.match_id));
    container.appendChild(card);
  });
}

function setupSearchPage() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  const handleSelectedFiles = (files) => {
    if (!files || files.length === 0) return;
    if (files.length === 1) {
      const f = files[0];
      const extOk = /\.(jpe?g|png)$/i.test(f.name);
      if (!extOk) {
        showSearchStatus("Unsupported file extension. Please upload a JPEG or PNG photograph.", "error");
        return;
      }
      if (f.size > 16 * 1024 * 1024) {
        showSearchStatus("File exceeds the 16 MB upload limit.", "error");
        return;
      }
      const url = URL.createObjectURL(f);
      setQueryStagePreview(url, f.name, `${(f.size / 1024).toFixed(1)} KB`, "Staged");
      document.getElementById("dropzone-label").textContent = f.name;
      document.getElementById("dropzone-meta").textContent = `${(f.size / 1024).toFixed(1)} KB · Ready for 6-stage verification`;
    } else {
      setQueryStagePreview(null, `${files.length} files staged`, "Batch", "Batch");
      document.getElementById("dropzone-label").textContent = `${files.length} photographs selected`;
      document.getElementById("dropzone-meta").textContent = "Multi-file batch ingestion ready";
    }
  };

  fileInput.addEventListener("change", () => handleSelectedFiles(fileInput.files));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) {
      fileInput.files = e.dataTransfer.files;
      handleSelectedFiles(e.dataTransfer.files);
    }
  });

  async function submitFiles(runSearch) {
    const files = fileInput.files;
    if (!files || files.length === 0) {
      showSearchStatus("Select or drop one or more JPEG/PNG photographs first.", "error");
      return;
    }

    if (files.length > 1) {
      const fd = new FormData();
      Array.from(files).forEach((f) => fd.append("files", f));
      fd.append("run_search", runSearch ? "true" : "false");
      fd.append("claim_prefix", document.getElementById("inp-claim-id").value.trim() || "CLM_BATCH");
      fd.append("farmer_id", document.getElementById("inp-farmer-id").value.trim());
      fd.append("plot_id", document.getElementById("inp-plot-id").value.trim());
      fd.append("crop_type", document.getElementById("inp-crop-type").value);
      fd.append("location", document.getElementById("inp-location").value.trim());
      fd.append("season", document.getElementById("inp-season").value.trim());
      fd.append("ann_backend", document.getElementById("inp-ann-backend").value);
      fd.append("policy", document.getElementById("inp-policy").value);
      fd.append("candidate_k", document.getElementById("inp-candidate-k").value);
      fd.append("tile_count", document.getElementById("inp-tile-count").value);

      setSearchProgress(40);
      showSearchStatus(`Processing batch of ${files.length} photographs...`, "info");
      try {
        const res = await apiJson("/api/images/batch", { method: "POST", body: fd });
        setSearchProgress(100);
        showSearchStatus(`Batch complete: ${res.succeeded} succeeded, ${res.failed} failed out of ${res.total}.`, res.failed > 0 ? "info" : "success");
        const lastWithSearch = [...(res.items || [])].reverse().find((it) => it.search);
        if (lastWithSearch) renderSearchOutput(lastWithSearch.search);
        loadIndexedImagesForSelect();
      } catch (err) {
        setSearchProgress(null);
        showSearchStatus(err.message, "error");
      }
      return;
    }

    const file = files[0];
    const fd = new FormData();
    fd.append("file", file);
    fd.append("claim_id", document.getElementById("inp-claim-id").value.trim());
    fd.append("farmer_id", document.getElementById("inp-farmer-id").value.trim());
    fd.append("plot_id", document.getElementById("inp-plot-id").value.trim());
    fd.append("crop_type", document.getElementById("inp-crop-type").value);
    fd.append("location", document.getElementById("inp-location").value.trim());
    fd.append("season", document.getElementById("inp-season").value.trim());
    fd.append("tile_count", document.getElementById("inp-tile-count").value);

    if (runSearch) {
      fd.append("ann_backend", document.getElementById("inp-ann-backend").value);
      fd.append("policy", document.getElementById("inp-policy").value);
      fd.append("candidate_k", document.getElementById("inp-candidate-k").value);
      setSearchProgress(48);
      showSearchStatus("Running dHash BK-tree, 14-tile SSCD ANN retrieval, and RANSAC geometric verification...", "info");
      try {
        const res = await apiJson("/api/search", { method: "POST", body: fd });
        setSearchProgress(100);
        showSearchStatus(
          `Investigation complete · ${res.ransac_calls} RANSAC check${res.ransac_calls === 1 ? "" : "s"} in ${fmtNum(res.total_latency_ms, 1)} ms (${res.search_run_id})`,
          "success"
        );
        renderSearchOutput(res);
        loadIndexedImagesForSelect();
        loadDashboard();
      } catch (err) {
        setSearchProgress(null);
        showSearchStatus(err.message, "error");
      }
    } else {
      setSearchProgress(55);
      showSearchStatus("Indexing photograph into SQLite, BK-tree, and vector indexes...", "info");
      try {
        const res = await apiJson("/api/images", { method: "POST", body: fd });
        setSearchProgress(100);
        const cachedNote = res.image.embedding_cached ? " (reused SSCD embeddings from SHA-256 cache)" : "";
        showSearchStatus(`Indexed ${res.image.image_id} (SHA-256: ${res.image.sha256.slice(0, 14)}...)${cachedNote}`, "success");
        loadIndexedImagesForSelect();
      } catch (err) {
        setSearchProgress(null);
        showSearchStatus(err.message, "error");
      }
    }
  }

  document.getElementById("upload-search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitFiles(true);
  });
  document.getElementById("btn-index-only").addEventListener("click", () => submitFiles(false));

  document.getElementById("btn-search-existing").addEventListener("click", async () => {
    const imgId = document.getElementById("existing-image-select").value;
    if (!imgId) return;
    setSearchProgress(45);
    showSearchStatus(`Running multi-stage search for ${imgId}...`, "info");
    try {
      const res = await apiJson("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: imgId,
          ann_backend: document.getElementById("inp-ann-backend").value,
          policy: document.getElementById("inp-policy").value,
          candidate_k: Number(document.getElementById("inp-candidate-k").value),
          tile_count: Number(document.getElementById("inp-tile-count").value),
        }),
      });
      setSearchProgress(100);
      showSearchStatus(`Search complete in ${res.total_latency_ms} ms (${res.ransac_calls} RANSAC verifications).`, "success");
      renderSearchOutput(res);
    } catch (err) {
      setSearchProgress(null);
      showSearchStatus(err.message, "error");
    }
  });
}

/* ---------------- PAGE 3: MATCH QUEUE ---------------- */
async function loadMatches() {
  try {
    const data = await apiJson("/api/matches?limit=250");
    state.matchesCache = data.matches || [];
    renderMatchesTable();
  } catch (err) {
    showToast(`Failed to load matches: ${err.message}`, "error");
  }
}

function renderMatchesTable() {
  const filterStatus = document.getElementById("match-status-filter").value;
  const sortMode = document.getElementById("match-sort-select")?.value || "seq";
  const searchVal = (document.getElementById("match-search-input").value || "").trim().toLowerCase();
  const catFilter = state.matchCategory || "ALL";
  const tbody = document.getElementById("matches-table-body");
  const cardsGrid = document.getElementById("matches-cards-grid");
  tbody.innerHTML = "";
  cardsGrid.innerHTML = "";

  const effectiveStatus = (m) => m.curator_status || m.status || "PENDING REVIEW";

  let filtered = state.matchesCache.filter((m) => {
    const eff = effectiveStatus(m);
    if (filterStatus !== "ALL" && eff !== filterStatus && m.status !== filterStatus) return false;
    if (catFilter !== "ALL") {
      if (catFilter === "rejected") {
        if (eff !== "REJECTED" && m.status !== "REJECTED") return false;
      } else if (catFilter === "pending_review") {
        if (eff !== "PENDING REVIEW" && eff !== "CANDIDATE") return false;
      } else if (m.category_key !== catFilter) {
        return false;
      }
    }
    if (!searchVal) return true;
    const hay = `${m.case_id || ""} ${m.title || ""} ${m.category_label || ""} ${m.source_dataset || ""} ${m.match_id} ${m.query_claim_id || ""} ${m.candidate_claim_id || ""} ${m.query_filename || ""} ${m.candidate_filename || ""}`.toLowerCase();
    return hay.includes(searchVal);
  });

  filtered = [...filtered].sort((a, b) => {
    if (sortMode === "prob_desc") return Number(b.calibrated_probability || 0) - Number(a.calibrated_probability || 0);
    if (sortMode === "inliers_desc") return Number(b.ransac_inliers || 0) - Number(a.ransac_inliers || 0);
    if (sortMode === "date_desc") return String(b.case_date || b.created_at || "").localeCompare(String(a.case_date || a.created_at || ""));
    return Number(a.sequence_order || 999) - Number(b.sequence_order || 999);
  });

  document.getElementById("matches-count-tag").textContent = `${filtered.length} case${filtered.length === 1 ? "" : "s"}`;

  if (filtered.length === 0) {
    cardsGrid.innerHTML = `<div class="panel muted" style="grid-column:1/-1;text-align:center;padding:28px;">No curated cases match the active filters.</div>`;
    tbody.innerHTML = `<tr><td colspan="11" class="muted" style="text-align:center;padding:24px;">No matches match the current filter.</td></tr>`;
    return;
  }

  const priorityBadge = (pri) => {
    const p = String(pri || "MEDIUM").toUpperCase();
    const cls = p === "HIGH" ? "badge-rejected" : p === "REVIEW" ? "badge-weak" : p === "LOW" ? "badge-benign" : "badge-candidate";
    return `<span class="badge ${cls}">${escapeHtml(p)}</span>`;
  };

  filtered.forEach((m) => {
    const qUrl = m.query_image_url || `/api/images/${encodeURIComponent(m.query_image_id)}/file`;
    const cUrl = m.candidate_image_url || `/api/images/${encodeURIComponent(m.candidate_image_id)}/file`;
    const effStatus = effectiveStatus(m);
    const caseCode = m.case_id || m.match_id.slice(0, 10);
    const catLbl = m.category_label || m.query_transform_type || "Submission";
    const provLbl = m.provenance_label || (m.query_is_synthetic ? "Synthetic transformation" : "Live submission");
    const dateStr = String(m.case_date || m.created_at || "").slice(0, 10) || "Not available";

    // Case Card
    const card = document.createElement("article");
    card.className = "pair-card";
    card.innerHTML = `
      <div class="pair-card-head">
        <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
          <span class="pair-case-id">${escapeHtml(caseCode)}</span>
          <span class="tag">${escapeHtml(catLbl)}</span>
          ${m.source_dataset ? `<span class="tag">${escapeHtml(m.source_dataset)}</span>` : ""}
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          ${statusBadgeHtml(effStatus, !!m.is_benign_repeat_suppressed)}
          ${priorityBadge(m.priority)}
        </div>
      </div>
      <div>
        <h3 class="pair-title">${escapeHtml(m.title || `${m.query_claim_id || m.query_image_id} ↔ ${m.candidate_claim_id || m.candidate_image_id}`)}</h3>
        <p class="pair-sub">${escapeHtml(m.subtitle || m.decision_notes || "")}</p>
      </div>
      <div class="pair-thumbs">
        <div class="pair-thumb-box">
          <img src="${qUrl}" alt="Query ${escapeHtml(m.query_filename || "")}" />
          <div class="pair-thumb-cap">
            <span>QUERY · ${escapeHtml(shortClaimLabel(m.query_claim_id || m.query_image_id))}</span>
            <span>${m.query_width || "-"}×${m.query_height || "-"}</span>
          </div>
        </div>
        <div class="pair-link-icon" aria-hidden="true">${m.category_key === "exact_duplicate" ? "≡" : "↔"}</div>
        <div class="pair-thumb-box">
          <img src="${cUrl}" alt="Candidate ${escapeHtml(m.candidate_filename || "")}" />
          <div class="pair-thumb-cap">
            <span>CAND · ${escapeHtml(shortClaimLabel(m.candidate_claim_id || m.candidate_image_id))}</span>
            <span>${m.candidate_width || "-"}×${m.candidate_height || "-"}</span>
          </div>
        </div>
      </div>
      <div class="pair-metrics-strip">
        <div class="pair-m"><span>Cal. Prob</span><strong>${fmtNum(m.calibrated_probability, 3)}</strong></div>
        <div class="pair-m"><span>SSCD Global / Tile</span><strong>${fmtNum(m.global_similarity, 2)} / ${fmtNum(m.best_tile_similarity, 2)}</strong></div>
        <div class="pair-m"><span>RANSAC Inliers</span><strong>${m.ransac_inliers ?? "Not available"}</strong></div>
        <div class="pair-m"><span>dHash Dist</span><strong>${m.hash_distance !== null && m.hash_distance !== undefined ? `${m.hash_distance}b` : "Not available"}</strong></div>
      </div>
      <div class="pair-card-foot">
        <span class="subtle mono" style="font-size:10.5px;">${escapeHtml(provLbl)} · ${escapeHtml(dateStr)}</span>
        <button class="btn btn-secondary btn-sm btn-open-case">Inspect Evidence →</button>
      </div>
    `;
    card.addEventListener("click", () => openInspection(m.match_id));
    cardsGrid.appendChild(card);

    // Dense Table Row
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>
        <div class="table-pair-thumbs">
          <img class="thumb-sm" src="${qUrl}" alt="Query" style="width:34px;height:34px;" />
          <img class="thumb-sm" src="${cUrl}" alt="Candidate" style="width:34px;height:34px;" />
        </div>
      </td>
      <td><div class="mono" style="font-weight:600;color:var(--cyan);">${escapeHtml(caseCode)}</div><div class="subtle" style="font-size:10.5px;">${escapeHtml(catLbl)}</div></td>
      <td class="mono" style="font-size:11.5px;">${escapeHtml(shortClaimLabel(m.query_claim_id || m.query_image_id))}</td>
      <td class="mono" style="font-size:11.5px;">${escapeHtml(shortClaimLabel(m.candidate_claim_id || m.candidate_image_id))}</td>
      <td class="mono">${m.hash_distance ?? "-"}</td>
      <td class="mono">${fmtNum(m.global_similarity, 2)} / ${fmtNum(m.best_tile_similarity, 2)} (${m.tile_votes ?? 0})</td>
      <td class="mono">${m.orb_matches ?? 0} / ${m.sift_matches ?? 0}</td>
      <td class="mono">${m.ransac_inliers ?? 0} (${fmtNum(m.inlier_ratio, 2)})</td>
      <td class="mono"><strong>${fmtNum(m.calibrated_probability, 3)}</strong></td>
      <td><div style="display:flex;flex-direction:column;gap:3px;align-items:flex-start;">${statusBadgeHtml(effStatus, !!m.is_benign_repeat_suppressed)}${priorityBadge(m.priority)}</div></td>
      <td><button class="btn btn-secondary btn-sm">Inspect</button></td>
    `;
    tr.querySelector("button").addEventListener("click", (e) => {
      e.stopPropagation();
      openInspection(m.match_id);
    });
    tr.addEventListener("click", () => openInspection(m.match_id));
    tbody.appendChild(tr);
  });
}

/* ---------------- PAGE 4: CLAIM NETWORK ---------------- */
async function loadGraph() {
  try {
    state.graphData = await apiJson("/api/clusters");
    renderClaimGraph();
  } catch (err) {
    showToast(`Failed to load claim network: ${err.message}`, "error");
  }
}

function renderClaimGraph() {
  const data = state.graphData;
  if (!data) return;

  const edges = state.graphMode === "robust" ? (data.edges || []).filter((e) => e.edge_strength === "strong") : (data.edges || []);
  renderGraphEdgesTable(edges);

  const svg = document.getElementById("claim-graph-svg");
  const tooltip = document.getElementById("graph-tooltip");
  svg.innerHTML = "";
  const W = 860;
  const H = 540;

  const nodeIds = Array.from(new Set((data.nodes || []).map((n) => n.claim_id)));
  const nodeMap = {};
  (data.nodes || []).forEach((n) => {
    nodeMap[n.claim_id] = n;
  });

  // Determine active cluster filter highlight
  let highlightedMembers = null;
  if (state.highlightedClusterId) {
    const allCl = [...(data.provisional_clusters || []), ...(data.robust_clusters || [])];
    const found = allCl.find((c) => c.cluster_id === state.highlightedClusterId);
    if (found) highlightedMembers = new Set(found.members || []);
  }
  document.getElementById("btn-clear-cluster-highlight").classList.toggle("hidden", !highlightedMembers);

  if (nodeIds.length === 0) {
    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", "50%");
    txt.setAttribute("y", "50%");
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", "#64748b");
    txt.textContent = "No verified cross-claim edges yet.";
    svg.appendChild(txt);
    renderClusterLists(data);
    return;
  }

  // Expanded force-directed layout across component bounds
  const pos = {};
  nodeIds.forEach((id, i) => {
    const ang = (2 * Math.PI * i) / nodeIds.length;
    pos[id] = { x: W / 2 + Math.cos(ang) * 290, y: H / 2 + Math.sin(ang) * 190 };
  });

  for (let iter = 0; iter < 180; iter++) {
    const disp = {};
    nodeIds.forEach((id) => (disp[id] = { x: 0, y: 0 }));
    for (let i = 0; i < nodeIds.length; i++) {
      for (let j = i + 1; j < nodeIds.length; j++) {
        const u = nodeIds[i];
        const v = nodeIds[j];
        const dx = pos[u].x - pos[v].x;
        const dy = pos[u].y - pos[v].y;
        const dist = Math.max(28, Math.hypot(dx, dy));
        const rep = 22000 / (dist * dist);
        disp[u].x += (dx / dist) * rep;
        disp[u].y += (dy / dist) * rep;
        disp[v].x -= (dx / dist) * rep;
        disp[v].y -= (dy / dist) * rep;
      }
    }
    edges.forEach((e) => {
      if (!pos[e.source_claim_id] || !pos[e.target_claim_id]) return;
      const dx = pos[e.target_claim_id].x - pos[e.source_claim_id].x;
      const dy = pos[e.target_claim_id].y - pos[e.source_claim_id].y;
      const dist = Math.max(1, Math.hypot(dx, dy));
      const attr = (dist - 155) * 0.065;
      disp[e.source_claim_id].x += (dx / dist) * attr;
      disp[e.source_claim_id].y += (dy / dist) * attr;
      disp[e.target_claim_id].x -= (dx / dist) * attr;
      disp[e.target_claim_id].y -= (dy / dist) * attr;
    });
    nodeIds.forEach((id) => {
      disp[id].x += (W / 2 - pos[id].x) * 0.005;
      disp[id].y += (H / 2 - pos[id].y) * 0.005;
      pos[id].x = Math.max(85, Math.min(W - 85, pos[id].x + Math.max(-22, Math.min(22, disp[id].x))));
      pos[id].y = Math.max(55, Math.min(H - 60, pos[id].y + Math.max(-22, Math.min(22, disp[id].y))));
    });
  }

  // Fit simulated bounds comfortably inside 80% of viewport with padding
  if (nodeIds.length > 2) {
    const xs = nodeIds.map((id) => pos[id].x);
    const ys = nodeIds.map((id) => pos[id].y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = Math.max(120, maxX - minX);
    const spanY = Math.max(120, maxY - minY);
    const padX = 95;
    const padY = 62;
    nodeIds.forEach((id) => {
      pos[id].x = padX + ((pos[id].x - minX) / spanX) * (W - padX * 2);
      pos[id].y = padY + ((pos[id].y - minY) / spanY) * (H - padY * 2 - 14);
    });
  }

  const ns = "http://www.w3.org/2000/svg";
  // Background subtle coordinate grid
  const defs = document.createElementNS(ns, "defs");
  defs.innerHTML = `
    <pattern id="net-grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="rgba(148,163,184,0.05)" stroke-width="1"/>
    </pattern>
  `;
  svg.appendChild(defs);
  const bg = document.createElementNS(ns, "rect");
  bg.setAttribute("x", "-1000");
  bg.setAttribute("y", "-1000");
  bg.setAttribute("width", "3000");
  bg.setAttribute("height", "3000");
  bg.setAttribute("fill", "url(#net-grid)");
  svg.appendChild(bg);

  // Degree map for sizing nodes
  const deg = {};
  nodeIds.forEach((id) => (deg[id] = 0));
  edges.forEach((e) => {
    deg[e.source_claim_id] = (deg[e.source_claim_id] || 0) + 1;
    deg[e.target_claim_id] = (deg[e.target_claim_id] || 0) + 1;
  });

  // Draw edges
  edges.forEach((e) => {
    const p1 = pos[e.source_claim_id];
    const p2 = pos[e.target_claim_id];
    if (!p1 || !p2) return;

    const inCluster = !highlightedMembers || (highlightedMembers.has(e.source_claim_id) && highlightedMembers.has(e.target_claim_id));
    const strokeCol = e.is_bridge && e.edge_strength === "weak" ? CHART_COLORS.amber : e.edge_strength === "strong" ? CHART_COLORS.rose : "#fbbf24";

    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", p1.x);
    line.setAttribute("y1", p1.y);
    line.setAttribute("x2", p2.x);
    line.setAttribute("y2", p2.y);
    line.setAttribute("stroke", strokeCol);
    line.setAttribute("stroke-width", e.edge_strength === "strong" ? "3.5" : "2.2");
    line.setAttribute("stroke-opacity", inCluster ? "0.92" : "0.15");
    if (e.edge_strength === "weak") line.setAttribute("stroke-dasharray", "6,5");
    line.style.cursor = "pointer";

    line.addEventListener("mouseenter", (ev) => {
      tooltip.classList.remove("hidden");
      tooltip.innerHTML = `<div class="mono"><strong>${escapeHtml(e.source_claim_id)} ↔ ${escapeHtml(e.target_claim_id)}</strong></div>
        <div>Strength: ${e.edge_strength.toUpperCase()} ${e.is_bridge ? "· BRIDGE" : ""}</div>
        <div class="mono">Prob: ${fmtNum(e.calibrated_probability, 3)} · Inlier: ${fmtNum(e.inlier_ratio, 2)}</div>`;
    });
    line.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      tooltip.style.left = `${ev.clientX - rect.left + 12}px`;
      tooltip.style.top = `${ev.clientY - rect.top + 12}px`;
    });
    line.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));

    line.addEventListener("click", () => {
      const qThumb = `/api/images/${encodeURIComponent(e.query_image_id)}/file`;
      const cThumb = `/api/images/${encodeURIComponent(e.candidate_image_id)}/file`;
      document.getElementById("graph-selection-detail").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <strong class="mono">${escapeHtml(e.source_claim_id)} ↔ ${escapeHtml(e.target_claim_id)}</strong>
          ${e.is_bridge ? '<span class="badge badge-weak">TARJAN BRIDGE</span>' : '<span class="badge badge-verified">STRONG LINK</span>'}
        </div>
        <div class="mono muted">Prob: ${fmtNum(e.calibrated_probability, 3)} · Inlier Ratio: ${fmtNum(e.inlier_ratio, 2)} · Pairs: ${e.supporting_pairs_count}</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:10px 0;">
          <img src="${qThumb}" alt="Query" style="width:100%;height:72px;object-fit:cover;border-radius:4px;border:1px solid var(--border-subtle);" />
          <img src="${cThumb}" alt="Candidate" style="width:100%;height:72px;object-fit:cover;border-radius:4px;border:1px solid var(--border-subtle);" />
        </div>
        <button class="btn btn-primary btn-sm" style="width:100%;" onclick="openInspection('${escapeHtml(e.match_id)}')">Inspect Supporting Pair →</button>
      `;
    });
    svg.appendChild(line);

    if (e.is_bridge) {
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const len = Math.max(1, Math.hypot(dx, dy));
      const nx = -dy / len;
      const ny = dx / len;
      const mx = (p1.x + p2.x) / 2 + nx * 13;
      const my = (p1.y + p2.y) / 2 + ny * 13;
      const pill = document.createElementNS(ns, "rect");
      pill.setAttribute("x", mx - 24);
      pill.setAttribute("y", my - 8);
      pill.setAttribute("width", "48");
      pill.setAttribute("height", "15");
      pill.setAttribute("rx", "4");
      pill.setAttribute("fill", "#1b1407");
      pill.setAttribute("stroke", CHART_COLORS.amber);
      pill.setAttribute("stroke-opacity", inCluster ? "0.9" : "0.2");
      svg.appendChild(pill);

      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", mx);
      lbl.setAttribute("y", my + 2.5);
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("font-size", "9");
      lbl.setAttribute("font-family", "JetBrains Mono, monospace");
      lbl.setAttribute("font-weight", "600");
      lbl.setAttribute("fill", "#fbbf24");
      lbl.setAttribute("opacity", inCluster ? "1" : "0.2");
      lbl.textContent = "BRIDGE";
      svg.appendChild(lbl);
    }
  });

  // Draw nodes
  nodeIds.forEach((cid) => {
    const p = pos[cid];
    const nodeInfo = nodeMap[cid] || {};
    const inCluster = !highlightedMembers || highlightedMembers.has(cid);
    const radius = 15 + Math.min(8, (deg[cid] || 0) * 2);

    const g = document.createElementNS(ns, "g");
    g.style.cursor = "pointer";
    g.setAttribute("opacity", inCluster ? "1" : "0.22");

    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", p.x);
    circle.setAttribute("cy", p.y);
    circle.setAttribute("r", String(radius));
    circle.setAttribute("fill", "#0f1624");
    circle.setAttribute("stroke", highlightedMembers && highlightedMembers.has(cid) ? CHART_COLORS.cyan : CHART_COLORS.emerald);
    circle.setAttribute("stroke-width", "2.5");

    const labelW = Math.max(66, cid.length * 6.5 + 12);
    const labelBg = document.createElementNS(ns, "rect");
    labelBg.setAttribute("x", p.x - labelW / 2);
    labelBg.setAttribute("y", p.y + radius + 4);
    labelBg.setAttribute("width", String(labelW));
    labelBg.setAttribute("height", "16");
    labelBg.setAttribute("rx", "4");
    labelBg.setAttribute("fill", "rgba(7, 11, 18, 0.90)");
    labelBg.setAttribute("stroke", "rgba(148, 163, 184, 0.16)");

    const text = document.createElementNS(ns, "text");
    text.setAttribute("x", p.x);
    text.setAttribute("y", p.y + radius + 15);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("font-size", "10");
    text.setAttribute("font-family", "JetBrains Mono, monospace");
    text.setAttribute("font-weight", "600");
    text.setAttribute("fill", "#e2e8f0");
    text.textContent = cid;

    g.appendChild(circle);
    g.appendChild(labelBg);
    g.appendChild(text);

    g.addEventListener("mouseenter", () => {
      tooltip.classList.remove("hidden");
      tooltip.innerHTML = `<div class="mono"><strong>${escapeHtml(cid)}</strong></div>
        <div>Farmer: ${escapeHtml(nodeInfo.farmer_id || "-")} · Crop: ${escapeHtml(nodeInfo.crop_type || "-")}</div>
        <div>Degree: ${deg[cid] || 0} connected edges</div>`;
    });
    g.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      tooltip.style.left = `${ev.clientX - rect.left + 12}px`;
      tooltip.style.top = `${ev.clientY - rect.top + 12}px`;
    });
    g.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));

    g.addEventListener("click", async () => {
      try {
        const info = await apiJson(`/api/claims/${encodeURIComponent(cid)}`);
        const c = info.claim;
        const thumbs = (info.images || [])
          .slice(0, 2)
          .map(
            (im) =>
              `<img src="/api/images/${encodeURIComponent(im.image_id)}/file" alt="${escapeHtml(im.filename || im.image_id)}" style="width:100%;height:68px;object-fit:cover;border-radius:4px;border:1px solid var(--border-subtle);" />`
          )
          .join("");
        document.getElementById("graph-selection-detail").innerHTML = `
          <div><strong class="mono">${escapeHtml(c.claim_id)}</strong></div>
          <div style="margin-top:4px;">Farmer: <span class="mono">${escapeHtml(c.farmer_id || "-")}</span> · Plot: <span class="mono">${escapeHtml(c.plot_id || "-")}</span></div>
          <div>Crop / Season: ${escapeHtml(c.crop_type || "-")} / ${escapeHtml(c.season || "-")}</div>
          <div>Location: ${escapeHtml(c.location || "-")}</div>
          <div class="mono muted" style="margin-top:4px;">Indexed Photos: ${info.images.length} · Graph Edges: ${info.edges.length}</div>
          ${thumbs ? `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(80px,1fr));gap:8px;margin-top:8px;">${thumbs}</div>` : ""}
        `;
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    svg.appendChild(g);
  });

  renderClusterLists(data);
}

function renderClusterLists(data) {
  const renderList = (containerId, list) => {
    const box = document.getElementById(containerId);
    box.innerHTML = "";
    if (!list || list.length === 0) {
      box.innerHTML = `<div class="subtle" style="font-size:12px;">No multi-claim clusters detected.</div>`;
      return;
    }
    list.forEach((cl) => {
      const div = document.createElement("div");
      div.className = `cluster-item ${state.highlightedClusterId === cl.cluster_id ? "active" : ""}`;
      div.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <strong class="mono">${escapeHtml(cl.cluster_id)}</strong>
          <span>${cl.size} claims ${cl.is_fragile ? '<span class="badge badge-weak">FRAGILE</span>' : ""}</span>
        </div>
        <div class="mono subtle" style="margin-top:4px;font-size:11px;">${escapeHtml((cl.members || []).join(", "))}</div>
        <div class="muted" style="font-size:11px;margin-top:3px;">Avg Prob: ${fmtNum(cl.avg_probability, 3)} · Min Prob: ${fmtNum(cl.min_probability, 3)}</div>
      `;
      div.addEventListener("click", () => {
        state.highlightedClusterId = state.highlightedClusterId === cl.cluster_id ? null : cl.cluster_id;
        renderClaimGraph();
      });
      box.appendChild(div);
    });
  };
  renderList("provisional-clusters-list", data.provisional_clusters);
  renderList("robust-clusters-list", data.robust_clusters);
}

function renderGraphEdgesTable(edges) {
  const tbody = document.getElementById("graph-edges-table-body");
  tbody.innerHTML = "";
  if (!edges || edges.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center;padding:22px;">No cross-claim edges in current mode.</td></tr>`;
    return;
  }
  edges.forEach((e) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${escapeHtml(e.source_claim_id)}</td>
      <td class="mono">${escapeHtml(e.target_claim_id)}</td>
      <td><span class="badge ${e.edge_strength === "strong" ? "badge-verified" : "badge-weak"}">${escapeHtml(e.edge_strength)}</span></td>
      <td>${e.is_bridge ? '<span class="badge badge-weak">TARJAN BRIDGE</span>' : '<span class="subtle">No</span>'}</td>
      <td class="mono">${fmtNum(e.calibrated_probability, 3)}</td>
      <td class="mono">${fmtNum(e.inlier_ratio, 2)}</td>
      <td class="mono">${e.supporting_pairs_count}</td>
      <td><button class="btn btn-secondary btn-sm">Inspect</button></td>
    `;
    tr.querySelector("button").addEventListener("click", () => openInspection(e.match_id));
    tbody.appendChild(tr);
  });
}

/* ---------------- PAGE 5: ANN & BENCHMARKS ---------------- */
async function loadBenchmarks() {
  try {
    const [suiteRes, realRes] = await Promise.all([
      apiJson("/api/benchmark"),
      apiJson("/api/benchmark/real"),
    ]);
    state.suiteBenchCache = suiteRes;
    state.realBenchCache = realRes;

    // CSV download links
    const csvDiv = document.getElementById("csv-download-links");
    csvDiv.innerHTML = "";
    (suiteRes.csv_files || []).forEach((fname) => {
      const a = document.createElement("a");
      a.href = `/api/benchmark/csv/${encodeURIComponent(fname)}`;
      a.className = "btn btn-secondary btn-sm";
      a.textContent = fname;
      csvDiv.appendChild(a);
    });

    if (state.benchmarkMode === "suite") {
      renderSuiteBenchmarkView(suiteRes);
    } else {
      renderRealBenchmarkView(realRes);
    }
  } catch (err) {
    showToast(`Benchmark load error: ${err.message}`, "error");
  }
}

function renderRealBenchmarkView(realRes) {
  const rb = realRes.real_benchmark || {};
  const val = realRes.dataset_validation || {};
  const ds3 = rb.dataset3_agricultural_copy_benchmark || {};
  const ds3Val = val.dataset3_agricultural_copy_benchmark || {};
  const ds1 = rb.dataset1_general_copy_detection || {};

  document.getElementById("real-integrity-badge").textContent = val.integrity_status || "UNAVAILABLE";
  document.getElementById("real-dataset-meta").innerHTML = `
    <span><strong>Dataset 1 (INRIA Copydays):</strong> ${ds1.copydays?.tile_1?.num_originals ?? "-"} originals, ${ds1.copydays?.tile_1?.num_queries ?? "-"} strong queries (14-tile R@5 = ${fmtNum(ds1.copydays?.tile_14?.copy_recall_at_5, 4)})</span>
    <span><strong>Dataset 3 (Real Agricultural):</strong> ${ds3Val.total_images ?? "-"} images (${ds3Val.total_original_images ?? "-"} originals, ${ds3Val.total_transformed_images ?? "-"} transforms, ${ds3Val.total_hard_negative_images ?? "-"} hard negatives)</span>
    <span><strong>Splits (70/15/15):</strong> train=${ds3Val.split_image_counts?.train ?? "-"}, val=${ds3Val.split_image_counts?.val ?? "-"}, test=${ds3Val.split_image_counts?.test ?? "-"}</span>
  `;

  const annRows = ds3.ann_benchmark || [];
  if (annRows.length > 0) {
    // 1. ANN Recall@10 vs Copy Recall@10 bar chart
    destroyChart("realAnnRecall");
    state.charts.realAnnRecall = new Chart(document.getElementById("chart-real-ann-recall"), {
      type: "bar",
      data: {
        labels: annRows.map((r) => r.backend.toUpperCase()),
        datasets: [
          { label: "ANN Recall@10 (Index Fidelity vs Exact)", data: annRows.map((r) => r.ann_recall_at_10), backgroundColor: CHART_COLORS.cyan, borderRadius: 4 },
          { label: "Copy-Detection Recall@10 (Source Found)", data: annRows.map((r) => r.copy_recall_at_10), backgroundColor: CHART_COLORS.emerald, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.08 } },
        plugins: { legend: { position: "bottom" } },
      },
    });

    // 2. Recall vs p50 Latency bubble chart (size proportional to memory_mb)
    destroyChart("realAnnTradeoff");
    state.charts.realAnnTradeoff = new Chart(document.getElementById("chart-real-ann-tradeoff"), {
      type: "bubble",
      data: {
        datasets: annRows.map((r, i) => {
          const palette = [CHART_COLORS.slate, CHART_COLORS.amber, CHART_COLORS.emerald, CHART_COLORS.cyan, CHART_COLORS.violet];
          return {
            label: r.backend.toUpperCase(),
            data: [{ x: r.p50_latency_ms, y: r.ann_recall_at_10, r: Math.max(6, Math.min(20, Math.sqrt(r.memory_mb) * 5)) }],
            backgroundColor: palette[i % palette.length],
          };
        }),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "p50 Query Latency (ms)" }, beginAtZero: true },
          y: { title: { display: true, text: "ANN Recall@10" }, min: 0, max: 1.1 },
        },
        plugins: {
          legend: { position: "bottom" },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const row = annRows[ctx.datasetIndex];
                return `${row.backend.toUpperCase()}: ANN R@10=${row.ann_recall_at_10}, Copy R@10=${row.copy_recall_at_10}, p50=${row.p50_latency_ms} ms, Mem=${row.memory_mb} MB`;
              },
            },
          },
        },
      },
    });

    // Populate ANN Table
    const tbody = document.getElementById("real-ann-table-body");
    tbody.innerHTML = annRows
      .map(
        (r) => `
      <tr>
        <td class="mono"><strong>${escapeHtml(r.backend.toUpperCase())}</strong></td>
        <td class="mono">${Number(r.indexed_tile_vectors).toLocaleString()}</td>
        <td class="mono">${fmtNum(r.ann_recall_at_10, 4)}</td>
        <td class="mono">${fmtNum(r.copy_recall_at_10, 4)}</td>
        <td class="mono">${fmtNum(r.build_time_ms, 2)} ms</td>
        <td class="mono">${fmtNum(r.p50_latency_ms, 3)} ms</td>
        <td class="mono">${fmtNum(r.p95_latency_ms, 3)} ms</td>
        <td class="mono">${fmtNum(r.qps, 1)}</td>
        <td class="mono">${fmtNum(r.memory_mb, 3)}</td>
      </tr>`
      )
      .join("");
  }

  // 3. Transformation breakdown chart
  const tb = ds3.transform_breakdown || [];
  if (tb.length > 0) {
    destroyChart("realTransforms");
    state.charts.realTransforms = new Chart(document.getElementById("chart-real-transforms"), {
      type: "bar",
      data: {
        labels: tb.map((r) => r.transform_category.replace(/_/g, " ")),
        datasets: [
          { label: "SSCD Global (1-vec)", data: tb.map((r) => r.sscd_global_recall), backgroundColor: CHART_COLORS.amber, borderRadius: 3 },
          { label: "SSCD 14-Tile", data: tb.map((r) => r.sscd_14tile_recall), backgroundColor: CHART_COLORS.cyan, borderRadius: 3 },
          { label: "Full Calibrated Pipeline", data: tb.map((r) => r.full_pipeline_recall), backgroundColor: CHART_COLORS.emerald, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.08 } },
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  // 4. Hard negative FPR vs precision
  const cdMetrics = ds3.copy_detection_test_metrics || [];
  const hn = ds3.hard_negative_evaluation || {};
  if (cdMetrics.length > 0) {
    destroyChart("realHardNeg");
    const labels = ["dHash Only", "SSCD 14-Tile Only", "ORB+RANSAC", "SIFT+RANSAC", "Full Calibrated"];
    const fprs = [
      hn.dhash_hard_neg_fpr ?? 0,
      hn.sscd_14tile_hard_neg_fpr ?? 0,
      hn.orb_hard_neg_fpr ?? 0,
      hn.sift_hard_neg_fpr ?? 0,
      hn.full_pipeline_hard_neg_fpr ?? 0,
    ];
    const mapKeys = ["dHash_Only", "SSCD_14Tile_Only", "ORB_RANSAC_Only", "SIFT_RANSAC_Only", "Full_Pipeline_Calibrated"];
    const precs = mapKeys.map((k) => cdMetrics.find((m) => m.method === k)?.precision ?? 0);

    state.charts.realHardNeg = new Chart(document.getElementById("chart-real-hardneg"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "Test Precision", data: precs, backgroundColor: CHART_COLORS.emerald, borderRadius: 4 },
          { label: "Hard-Negative FPR (Lower = Better)", data: fprs, backgroundColor: CHART_COLORS.rose, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.08 } },
        plugins: { legend: { position: "bottom" } },
      },
    });
  }
}

function renderSuiteBenchmarkView(data) {
  const exps = data.experiments || {};
  const firstRun = Object.values(exps)[0];
  if (firstRun) {
    const ds = firstRun.dataset_summary || {};
    const hw = firstRun.hardware_info || {};
    document.getElementById("benchmark-meta").innerHTML = `
      <span><strong>Dataset:</strong> ${escapeHtml(ds.dataset_name || "Benchmark")} (Synthetic=${ds.is_synthetic})</span>
      <span><strong>Images:</strong> ${ds.total_images || "-"}</span>
      <span><strong>CPU / RAM:</strong> ${hw.cpu_count_logical || "-"} threads, ${hw.ram_total_gb || "-"} GB</span>
      <span><strong>Seed:</strong> ${firstRun.seed}</span>
    `;
  }

  renderSuiteTable("");

  // E1: Crop Robustness
  if (exps.E1) {
    destroyChart("e1");
    const crops = ["100%", "80%", "50%", "25%", "10%"];
    const methods = [
      { key: "1_vec", label: "Global (1 vec)", color: CHART_COLORS.rose },
      { key: "5_tiles", label: "5-Tile Grid", color: CHART_COLORS.amber },
      { key: "14_tiles", label: "14-Tile Grid", color: CHART_COLORS.emerald },
    ];
    const r5 = (exps.E1.results || []).filter((r) => r.metric_name === "copy_recall_at_5");
    state.charts.e1 = new Chart(document.getElementById("chart-e1"), {
      type: "line",
      data: {
        labels: crops,
        datasets: methods.map((m) => ({
          label: m.label,
          borderColor: m.color,
          backgroundColor: m.color,
          tension: 0.25,
          data: crops.map((c) => r5.find((x) => x.method_name === m.key && x.extra?.crop_fraction === c)?.metric_value ?? null),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } }, plugins: { legend: { position: "bottom" } } },
    });
  }

  // E2: Scaling
  if (exps.E2) {
    destroyChart("e2");
    const sizes = [250, 1000, 4000, 10000];
    const methods = [
      { key: "exact", label: "Exact", color: CHART_COLORS.slate },
      { key: "lsh", label: "Custom LSH", color: CHART_COLORS.amber },
      { key: "hnsw", label: "FAISS HNSW", color: CHART_COLORS.emerald },
      { key: "ivfpq", label: "FAISS IVF-PQ", color: CHART_COLORS.cyan },
    ];
    const lats = (exps.E2.results || []).filter((r) => r.metric_name === "p50_latency_ms");
    state.charts.e2 = new Chart(document.getElementById("chart-e2"), {
      type: "line",
      data: {
        labels: sizes.map(String),
        datasets: methods.map((m) => ({
          label: m.label,
          borderColor: m.color,
          backgroundColor: m.color,
          tension: 0.2,
          data: sizes.map((s) => lats.find((x) => x.method_name === m.key && x.extra?.dataset_size === s)?.metric_value ?? null),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { title: { display: true, text: "p50 Latency (ms)" } } }, plugins: { legend: { position: "bottom" } } },
    });
  }

  // E3: Budget Scheduler (color-coded by policy family)
  if (exps.E3) {
    destroyChart("e3");
    const rows = exps.E3.results || [];
    const policies = Array.from(new Set(rows.map((r) => r.method_name)));
    const policyPalette = [CHART_COLORS.cyan, CHART_COLORS.emerald, CHART_COLORS.amber, CHART_COLORS.violet, CHART_COLORS.slate, CHART_COLORS.rose];
    const datasets = policies.map((p, idx) => {
      const col = policyPalette[idx % policyPalette.length];
      return {
        label: p,
        data: [
          {
            x: rows.find((r) => r.method_name === p && r.metric_name === "avg_ransac_calls")?.metric_value || 0,
            y: rows.find((r) => r.method_name === p && r.metric_name === "copy_recall")?.metric_value || 0,
            label: p,
          },
        ],
        backgroundColor: col,
        borderColor: col,
        pointRadius: 6.5,
        pointHoverRadius: 9,
      };
    });
    state.charts.e3 = new Chart(document.getElementById("chart-e3"), {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
          tooltip: { callbacks: { label: (ctx) => `${ctx.raw.label}: calls=${fmtNum(ctx.raw.x, 1)}, recall=${fmtNum(ctx.raw.y, 3)}` } },
        },
        scales: { x: { title: { display: true, text: "Avg RANSAC Calls" } }, y: { min: 0, max: 1.08, title: { display: true, text: "Verified Copy Recall" } } },
      },
    });
  }

  // E4: Hard Negatives
  if (exps.E4) {
    destroyChart("e4");
    const rows = exps.E4.results || [];
    const methods = Array.from(new Set(rows.map((r) => r.method_name)));
    const getVal = (m, k) => rows.find((r) => r.method_name === m && r.metric_name === k)?.metric_value || 0;
    state.charts.e4 = new Chart(document.getElementById("chart-e4"), {
      type: "bar",
      data: {
        labels: methods,
        datasets: [
          { label: "Precision", data: methods.map((m) => getVal(m, "precision")), backgroundColor: CHART_COLORS.emerald },
          { label: "Recall", data: methods.map((m) => getVal(m, "recall")), backgroundColor: CHART_COLORS.cyan },
          { label: "F1", data: methods.map((m) => getVal(m, "f1")), backgroundColor: CHART_COLORS.amber },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } }, plugins: { legend: { position: "bottom" } } },
    });
  }

  // E5: Cluster Contamination
  if (exps.E5) {
    destroyChart("e5");
    const rates = [0, 1, 2, 5, 10];
    const methods = [
      { key: "Plain_Union_Find", label: "Plain Union-Find", color: CHART_COLORS.rose },
      { key: "Bridge_Aware_Two_Level", label: "Bridge-Aware Two-Level", color: CHART_COLORS.emerald },
      { key: "Recompute_BFS", label: "Recompute-BFS", color: CHART_COLORS.cyan },
    ];
    const contams = (exps.E5.results || []).filter((r) => r.metric_name === "cluster_contamination");
    state.charts.e5 = new Chart(document.getElementById("chart-e5"), {
      type: "line",
      data: {
        labels: rates.map((r) => `${r}%`),
        datasets: methods.map((m) => ({
          label: m.label,
          borderColor: m.color,
          data: rates.map((rt) => contams.find((x) => x.method_name === m.key && x.extra?.false_edge_rate_pct === rt)?.metric_value ?? null),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } }, plugins: { legend: { position: "bottom" } } },
    });
  }

  // E6: Ablation
  if (exps.E6) {
    destroyChart("e6");
    const rows = exps.E6.results || [];
    const variants = Array.from(new Set(rows.map((r) => r.method_name)));
    const getVal = (m, k) => rows.find((r) => r.method_name === m && r.metric_name === k)?.metric_value || 0;
    state.charts.e6 = new Chart(document.getElementById("chart-e6"), {
      type: "bar",
      data: {
        labels: variants,
        datasets: [
          { label: "Precision", data: variants.map((m) => getVal(m, "precision")), backgroundColor: CHART_COLORS.emerald },
          { label: "Recall", data: variants.map((m) => getVal(m, "recall")), backgroundColor: CHART_COLORS.cyan },
          { label: "F1", data: variants.map((m) => getVal(m, "f1")), backgroundColor: CHART_COLORS.amber },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } }, plugins: { legend: { position: "bottom" } } },
    });
  }
}

function renderSuiteTable(query) {
  const exps = state.suiteBenchCache?.experiments || {};
  const tbody = document.getElementById("benchmark-table-body");
  tbody.innerHTML = "";
  const q = (query || "").trim().toLowerCase();

  Object.entries(exps).forEach(([expName, expObj]) => {
    (expObj.results || []).forEach((r) => {
      if (q && !`${expName} ${r.method_name} ${r.metric_name}`.toLowerCase().includes(q)) return;
      const ciStr = r.ci_low !== null && r.ci_high !== null ? `[${fmtNum(r.ci_low, 3)}, ${fmtNum(r.ci_high, 3)}]` : "-";
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${escapeHtml(expName)}</strong></td>
        <td class="mono">${escapeHtml(r.method_name)}</td>
        <td class="mono">${escapeHtml(r.metric_name)}</td>
        <td class="mono"><strong>${fmtNum(r.metric_value, 4)}</strong></td>
        <td class="mono">${ciStr}</td>
        <td class="mono subtle">${escapeHtml(formatExtraContext(r.extra))}</td>
      `;
      tbody.appendChild(tr);
    });
  });
}

/* ---------------- PAGE 6: EVIDENCE REVIEW & PAIR INSPECTION ---------------- */
function resetZoom() {
  state.zoom = { scale: 1, tx: 0, ty: 0 };
  applyZoomTransform();
}

function applyZoomTransform() {
  const { scale, tx, ty } = state.zoom;
  document.getElementById("zoom-level-label").textContent = `${scale.toFixed(1)}×`;
  document.querySelectorAll("[data-zoom-frame] img").forEach((img) => {
    img.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
  });
}

function setCompareMode(mode) {
  state.compareMode = mode;
  document.querySelectorAll("#compare-mode-toggle button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  document.getElementById("cmp-side-view").classList.toggle("hidden", mode !== "side");
  document.getElementById("cmp-slider-view").classList.toggle("hidden", mode !== "slider");
  document.getElementById("cmp-ransac-view").classList.toggle("hidden", mode !== "ransac");
}

function setupComparisonTools() {
  document.querySelectorAll("#compare-mode-toggle button").forEach((b) => {
    b.addEventListener("click", () => setCompareMode(b.dataset.mode));
  });

  document.getElementById("btn-zoom-in").addEventListener("click", () => {
    state.zoom.scale = Math.min(4.0, +(state.zoom.scale + 0.5).toFixed(1));
    applyZoomTransform();
  });
  document.getElementById("btn-zoom-out").addEventListener("click", () => {
    state.zoom.scale = Math.max(1.0, +(state.zoom.scale - 0.5).toFixed(1));
    if (state.zoom.scale === 1.0) {
      state.zoom.tx = 0;
      state.zoom.ty = 0;
    }
    applyZoomTransform();
  });
  document.getElementById("btn-zoom-reset").addEventListener("click", resetZoom);

  // Wheel & drag pan on zoom frames
  document.querySelectorAll("[data-zoom-frame]").forEach((frame) => {
    let dragging = false;
    let last = { x: 0, y: 0 };
    frame.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.25 : -0.25;
        state.zoom.scale = Math.max(1.0, Math.min(4.0, +(state.zoom.scale + delta).toFixed(2)));
        if (state.zoom.scale === 1.0) {
          state.zoom.tx = 0;
          state.zoom.ty = 0;
        }
        applyZoomTransform();
      },
      { passive: false }
    );
    frame.addEventListener("mousedown", (e) => {
      if (state.zoom.scale <= 1.0) return;
      dragging = true;
      last = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.zoom.tx += e.clientX - last.x;
      state.zoom.ty += e.clientY - last.y;
      last = { x: e.clientX, y: e.clientY };
      applyZoomTransform();
    });
    window.addEventListener("mouseup", () => (dragging = false));
  });

  // Before/After Slider interaction
  const stage = document.getElementById("cmp-slider-view");
  const handle = document.getElementById("ba-handle");
  const topLayer = document.getElementById("ba-top-layer");
  let sliding = false;
  const updateSlider = (clientX) => {
    const rect = stage.getBoundingClientRect();
    const pct = Math.max(2, Math.min(98, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
    handle.style.left = `${pct}%`;
    topLayer.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  };
  stage.addEventListener("mousedown", (e) => {
    sliding = true;
    updateSlider(e.clientX);
  });
  window.addEventListener("mousemove", (e) => {
    if (sliding) updateSlider(e.clientX);
  });
  window.addEventListener("mouseup", () => (sliding = false));
  stage.addEventListener("touchstart", (e) => {
    sliding = true;
    if (e.touches[0]) updateSlider(e.touches[0].clientX);
  });
  window.addEventListener("touchmove", (e) => {
    if (sliding && e.touches[0]) updateSlider(e.touches[0].clientX);
  });
  window.addEventListener("touchend", () => (sliding = false));
}

function renderEvidenceGroup(title, tagHtml, rows, openByDefault = true, extraHtml = "") {
  return `
    <details class="evidence-group" ${openByDefault ? "open" : ""}>
      <summary>
        <span>${escapeHtml(title)}</span>
        <span>${tagHtml}</span>
      </summary>
      <div class="ev-body">
        ${rows
          .map(
            ([k, v]) => `
          <div class="kv-row">
            <span class="kv-k">${escapeHtml(k)}</span>
            <span class="kv-v">${escapeHtml(v)}</span>
          </div>`
          )
          .join("")}
        ${extraHtml}
      </div>
    </details>
  `;
}

async function openInspection(matchId) {
  switchPage("inspect");
  resetZoom();
  setCompareMode("side");
  try {
    const d = await apiJson(`/api/matches/${encodeURIComponent(matchId)}`);
    state.currentInspectMatchId = matchId;
    document.getElementById("inspect-empty-state").classList.add("hidden");
    document.getElementById("inspect-content").classList.remove("hidden");

    document.getElementById("insp-title").textContent = `${d.match_id} · ${d.query_claim_id || d.query_image_id} ↔ ${d.candidate_claim_id || d.candidate_image_id}`;
    document.getElementById("insp-notes").textContent = d.decision_notes || "";
    const badge = document.getElementById("insp-status-badge");
    badge.outerHTML = statusBadgeHtml(d.status, !!d.is_benign_repeat_suppressed).replace('class="badge', 'id="insp-status-badge" class="badge');

    document.getElementById("insp-q-meta").textContent = `${d.query_filename} (${d.query_width}×${d.query_height})`;
    document.getElementById("insp-c-meta").textContent = `${d.candidate_filename} (${d.candidate_width}×${d.candidate_height})`;
    document.getElementById("insp-q-img").src = d.query_image_url;
    document.getElementById("insp-c-img").src = d.candidate_image_url;
    document.getElementById("ba-q-img").src = d.query_image_url;
    document.getElementById("ba-c-img").src = d.candidate_image_url;
    document.getElementById("insp-vis-img").src = d.visualization_url;
    document.getElementById("insp-ransac-summary").textContent = `${d.ransac_inliers} inliers · ratio ${fmtNum(d.inlier_ratio, 3)} · sane=${Boolean(d.transform_sane)}`;
    document.getElementById("btn-export-dossier").href = `/api/matches/${encodeURIComponent(matchId)}/export`;

    // Provenance & Transformation Disclosure Panel
    const provPanel = document.getElementById("insp-provenance-panel");
    if (d.provenance_label || d.title) {
      provPanel.classList.remove("hidden");
      document.getElementById("insp-case-title").textContent = `${d.case_id ? `${d.case_id} · ` : ""}${d.title || "Curated Evidence Scenario"}`;
      document.getElementById("insp-case-explanation").textContent = d.explanation || d.decision_notes || "";
      document.getElementById("insp-provenance-badge").textContent = d.provenance_label || "Demonstration Scenario";
      const tpStr = d.transform_params && Object.keys(d.transform_params).length ? formatExtraContext(d.transform_params) : "Not available";
      document.getElementById("insp-provenance-meta").innerHTML = `
        <span><strong>Dataset:</strong> ${escapeHtml(d.source_dataset || "Not available")} (${escapeHtml(d.source_license || "Academic")})</span>
        <span><strong>Category:</strong> ${escapeHtml(d.category_label || d.query_transform_type || "Not available")}</span>
        <span><strong>Transform Params:</strong> <span class="mono">${escapeHtml(tpStr)}</span></span>
        <span><strong>Provenance Tags:</strong> <span class="mono">${escapeHtml((d.provenance_tags || []).join(", ") || "demo_case")}</span></span>
      `;
    } else {
      provPanel.classList.add("hidden");
    }

    // Donor / Host / Spliced Region Breakdown (with bounding-box overlays)
    const splicePanel = document.getElementById("insp-splice-panel");
    if (d.donor_image_url || d.host_image_url || d.source_box || d.host_box) {
      splicePanel.classList.remove("hidden");
      const donorId = d.donor_image_id || d.candidate_image_id;
      const hostId = d.host_image_id || "-";
      document.getElementById("insp-splice-ids").textContent = `Donor: ${donorId} · Host: ${hostId}`;
      const renderBoxCard = (title, url, idLabel, box, boxClass, tagText) => `
        <div class="splice-card">
          <div class="img-panel-head"><span>${escapeHtml(title)}</span><span class="mono">${escapeHtml(idLabel)}</span></div>
          <div class="bbox-frame">
            <div class="bbox-inner">
              <img src="${url}" alt="${escapeHtml(title)}" data-box='${box ? JSON.stringify(box) : ""}' data-box-cls="${boxClass}" data-box-tag="${escapeHtml(tagText)}" />
            </div>
          </div>
        </div>
      `;
      const trioEl = document.getElementById("insp-splice-trio");
      const cards = [];
      cards.push(renderBoxCard("Donor Source Photo", d.donor_image_url || d.candidate_image_url, donorId, d.source_box, "donor", "COPIED REGION"));
      if (d.host_image_url) {
        cards.push(renderBoxCard("Host Background Photo", d.host_image_url, hostId, d.host_box, "", "TARGET SLOT"));
      }
      cards.push(renderBoxCard("Modified Query Photograph", d.query_image_url, d.query_image_id, d.host_box || d.source_box, "", "DETECTED PATCH"));
      trioEl.innerHTML = cards.join("");
      trioEl.style.gridTemplateColumns = `repeat(${cards.length}, minmax(0, 1fr))`;
      trioEl.querySelectorAll("img[data-box]").forEach((imgEl) => {
        const drawOverlay = () => {
          const raw = imgEl.getAttribute("data-box");
          if (!raw || !imgEl.naturalWidth || !imgEl.naturalHeight) return;
          const b = JSON.parse(raw);
          const wrap = imgEl.parentElement;
          wrap.querySelectorAll(".bbox-rect").forEach((el) => el.remove());
          const rect = document.createElement("div");
          rect.className = `bbox-rect ${imgEl.getAttribute("data-box-cls") || ""}`;
          const left = Math.max(0, Math.min(95, (b[0] / imgEl.naturalWidth) * 100));
          const top = Math.max(0, Math.min(95, (b[1] / imgEl.naturalHeight) * 100));
          const width = Math.max(4, Math.min(100 - left, ((b[2] - b[0]) / imgEl.naturalWidth) * 100));
          const height = Math.max(4, Math.min(100 - top, ((b[3] - b[1]) / imgEl.naturalHeight) * 100));
          rect.style.left = `${left}%`;
          rect.style.top = `${top}%`;
          rect.style.width = `${width}%`;
          rect.style.height = `${height}%`;
          rect.innerHTML = `<span class="bbox-tag">${imgEl.getAttribute("data-box-tag")}</span>`;
          wrap.appendChild(rect);
        };
        if (imgEl.complete) drawOverlay();
        else imgEl.addEventListener("load", drawOverlay);
      });
    } else {
      splicePanel.classList.add("hidden");
    }

    const mf = d.metadata_flags || {};
    const probPct = Math.round(Number(d.calibrated_probability || 0) * 100);
    const probFillColor =
      d.status === "VERIFIED REUSE" ? CHART_COLORS.emerald : d.status === "WEAK EVIDENCE" ? CHART_COLORS.amber : CHART_COLORS.rose;

    // 8 Visually Distinct Expandable Evidence Groups
    const groupsHtml = [
      renderEvidenceGroup(
        "1. File Integrity",
        mf.exact_sha256_match ? '<span class="badge badge-verified">EXACT SHA-256</span>' : '<span class="tag">Unique Streams</span>',
        [
          ["Exact SHA-256 Digest Match", mf.exact_sha256_match ? "YES (Byte-identical)" : "No"],
          ["Query Dimensions", `${d.query_width || "-"} × ${d.query_height || "-"} px`],
          ["Candidate Dimensions", `${d.candidate_width || "-"} × ${d.candidate_height || "-"} px`],
        ],
        true
      ),
      renderEvidenceGroup(
        "2. Perceptual Hashes",
        `<span class="tag">dHash ${d.hash_distance ?? "-"}b</span>`,
        [
          ["dHash Hamming Distance", `${d.hash_distance ?? "-"} / 64 bits`],
          ["pHash Hamming Distance", `${d.phash_distance ?? "-"} / 64 bits`],
          ["BK-Tree Gate Threshold", "≤ 10 bits (near-duplicate filter)"],
        ],
        true
      ),
      renderEvidenceGroup(
        "3. SSCD Embedding Similarity",
        `<span class="tag">${d.tile_votes || 0} / 14 tiles</span>`,
        [
          ["Global 512-d Cosine Sim", fmtNum(d.global_similarity, 4)],
          ["Best Multi-Scale Tile Sim", fmtNum(d.best_tile_similarity, 4)],
          ["Matching Tile Votes", `${d.tile_votes ?? 0} tiles`],
        ],
        true
      ),
      renderEvidenceGroup(
        "4. ANN Retrieval & Budget",
        `<span class="tag">${escapeHtml(d.ann_backend || "-")} · ${escapeHtml(d.policy_used || "-")}</span>`,
        [
          ["ANN Index Backend", String(d.ann_backend || "-").toUpperCase()],
          ["Verification Policy", d.policy_used || "-"],
          ["Retrieval / Verification Latency", `${fmtNum(d.retrieval_latency_ms, 1)} ms / ${fmtNum(d.verification_latency_ms, 1)} ms`],
          ["Total Pipeline Latency", `${fmtNum(d.total_latency_ms, 1)} ms`],
        ],
        true
      ),
      renderEvidenceGroup(
        "5. ORB / SIFT Correspondence",
        `<span class="tag">ORB ${d.orb_inliers ?? 0} · SIFT ${d.sift_inliers ?? 0}</span>`,
        [
          ["ORB Ratio-Test Matches / Inliers", `${d.orb_matches ?? 0} / ${d.orb_inliers ?? 0}`],
          ["SIFT Ratio-Test Matches / Inliers", `${d.sift_matches ?? 0} / ${d.sift_inliers ?? 0}`],
        ],
        true
      ),
      renderEvidenceGroup(
        "6. RANSAC Geometric Verification",
        d.transform_sane ? '<span class="badge badge-verified">SANE HOMOGRAPHY</span>' : '<span class="badge badge-rejected">FAILED SANITY</span>',
        [
          ["RANSAC Inliers & Ratio", `${d.ransac_inliers ?? 0} (${fmtNum(d.inlier_ratio, 3)})`],
          ["Normalized Spatial Spread", fmtNum(d.spatial_spread, 4)],
          ["Convex Hull Area Coverage", fmtNum(d.convex_hull_ratio, 4)],
          ["Estimated Scale / Rotation", `${fmtNum(d.estimated_scale, 3)}× / ${fmtNum(d.estimated_rotation_deg, 1)}°`],
        ],
        true
      ),
      renderEvidenceGroup(
        "7. Claim Metadata (Supporting Only)",
        mf.is_benign_same_plot_repeat ? '<span class="badge badge-benign">SAME PLOT REPEAT</span>' : '<span class="tag">Cross-Claim</span>',
        [
          ["Query Farmer / Plot", `${d.query_farmer_id || "Not available"} / ${d.query_plot_id || "Not available"}`],
          ["Candidate Farmer / Plot", `${d.candidate_farmer_id || "Not available"} / ${d.candidate_plot_id || "Not available"}`],
          ["Camera Models", `${d.query_camera || "Not available"} vs ${d.candidate_camera || "Not available"}`],
          ["EXIF Timestamps", `${d.query_timestamp || "Not available"} vs ${d.candidate_timestamp || "Not available"}`],
        ],
        true
      ),
      renderEvidenceGroup(
        "8. Final Evidence Assessment",
        statusBadgeHtml(d.status, !!d.is_benign_repeat_suppressed),
        [
          ["Calibrated Reuse Probability", `${fmtNum(d.calibrated_probability, 4)} (threshold ${fmtNum(d.threshold_used, 3)})`],
          ["Disposition Notice", "Quantitative & geometric evidence for human review only."],
        ],
        true,
        `<div class="prob-meter-wrap">
          <div class="prob-meter-label"><span>Calibrated Probability Meter</span><span class="mono">${probPct}%</span></div>
          <div class="prob-meter" title="Calibrated Probability ${probPct}%"><div class="prob-meter-fill" style="width:${probPct}%;background:${probFillColor};"></div></div>
        </div>`
      ),
    ].join("");

    document.getElementById("insp-evidence-groups").innerHTML = groupsHtml;

    // Feature Contributions Bar Chart
    destroyChart("inspContribs");
    const contribs = (d.feature_contributions || []).slice(0, 10);
    state.charts.inspContribs = new Chart(document.getElementById("chart-insp-contribs"), {
      type: "bar",
      data: {
        labels: contribs.map((c) => c.feature),
        datasets: [
          {
            label: "Log-Odds Impact",
            data: contribs.map((c) => c.contribution),
            backgroundColor: contribs.map((c) => (c.contribution >= 0 ? CHART_COLORS.emerald : CHART_COLORS.rose)),
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false } },
      },
    });
  } catch (err) {
    showToast(`Failed to inspect pair: ${err.message}`, "error");
  }
}

window.openInspection = openInspection;

/* ---------------- INIT ---------------- */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  document.getElementById("btn-mobile-menu").addEventListener("click", () => {
    const sb = document.getElementById("app-sidebar");
    const bd = document.getElementById("sidebar-backdrop");
    const opening = !sb.classList.contains("open");
    sb.classList.toggle("open", opening);
    bd?.classList.toggle("hidden", !opening);
  });

  document.getElementById("sidebar-backdrop")?.addEventListener("click", () => {
    document.getElementById("app-sidebar").classList.remove("open");
    document.getElementById("sidebar-backdrop").classList.add("hidden");
  });

  document.getElementById("btn-topbar-investigate").addEventListener("click", () => switchPage("search"));
  document.getElementById("btn-hero-investigate").addEventListener("click", () => switchPage("search"));
  document.getElementById("btn-hero-network").addEventListener("click", () => switchPage("graph"));
  document.getElementById("btn-view-all-matches").addEventListener("click", () => switchPage("matches"));
  document.getElementById("btn-empty-go-matches").addEventListener("click", () => switchPage("matches"));

  document.getElementById("btn-refresh-all").addEventListener("click", () => {
    const active = document.querySelector(".nav-item.active")?.dataset.page || "dashboard";
    switchPage(active);
    showToast("Telemetry refreshed from backend.", "info");
  });

  document.getElementById("btn-rebuild-index").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/indexes/rebuild", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ann_backend: "hnsw", tile_count: 14 }),
      });
      showToast(`Rebuilt indexes (${res.ann_backend}): ${res.hashes_indexed} hashes, ${res.tile_vectors} tile vectors.`, "success");
    } catch (err) {
      showToast(`Rebuild failed: ${err.message}`, "error");
    }
  });

  document.querySelectorAll("#overview-chart-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#overview-chart-toggle button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.overviewChartMode = btn.dataset.mode;
      renderOverviewChart();
    });
  });

  document.getElementById("match-status-filter").addEventListener("change", renderMatchesTable);
  document.getElementById("match-sort-select")?.addEventListener("change", renderMatchesTable);
  document.getElementById("match-search-input").addEventListener("input", renderMatchesTable);
  document.querySelectorAll("#match-category-chips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#match-category-chips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.matchCategory = chip.dataset.cat;
      renderMatchesTable();
    });
  });
  document.querySelectorAll("#matches-layout-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#matches-layout-toggle button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.matchesLayout = btn.dataset.layout;
      document.getElementById("matches-cards-grid").classList.toggle("hidden", state.matchesLayout !== "cards");
      document.getElementById("matches-table-panel").classList.toggle("hidden", state.matchesLayout !== "table");
    });
  });
  document.getElementById("btn-launch-presentation")?.addEventListener("click", () => switchPage("presentation"));

  document.getElementById("btn-pres-prev")?.addEventListener("click", () => renderPresentationSlide(state.presIndex - 1));
  document.getElementById("btn-pres-next")?.addEventListener("click", () => renderPresentationSlide(state.presIndex + 1));
  document.addEventListener("keydown", (e) => {
    if (!document.getElementById("page-presentation")?.classList.contains("active")) return;
    if (e.key === "ArrowRight") renderPresentationSlide(state.presIndex + 1);
    if (e.key === "ArrowLeft") renderPresentationSlide(state.presIndex - 1);
  });

  // Graph toggles
  document.getElementById("btn-view-provisional").addEventListener("click", () => {
    state.graphMode = "provisional";
    document.getElementById("btn-view-provisional").classList.add("active");
    document.getElementById("btn-view-robust").classList.remove("active");
    renderClaimGraph();
  });
  document.getElementById("btn-view-robust").addEventListener("click", () => {
    state.graphMode = "robust";
    document.getElementById("btn-view-robust").classList.add("active");
    document.getElementById("btn-view-provisional").classList.remove("active");
    renderClaimGraph();
  });
  document.querySelectorAll("#graph-layout-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#graph-layout-toggle button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const mode = btn.dataset.view;
      document.getElementById("graph-canvas-view").classList.toggle("hidden", mode !== "canvas");
      document.getElementById("graph-table-view").classList.toggle("hidden", mode !== "table");
    });
  });
  document.getElementById("btn-clear-cluster-highlight").addEventListener("click", () => {
    state.highlightedClusterId = null;
    renderClaimGraph();
  });

  // Benchmark mode toggles
  document.querySelectorAll("#benchmark-mode-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#benchmark-mode-toggle button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const mode = btn.dataset.mode;
      state.benchmarkMode = mode;
      document.getElementById("bench-real-view").classList.toggle("hidden", mode !== "real");
      document.getElementById("bench-suite-view").classList.toggle("hidden", mode !== "suite");
      requestAnimationFrame(() => {
        if (mode === "real" && state.realBenchCache) renderRealBenchmarkView(state.realBenchCache);
        if (mode === "suite" && state.suiteBenchCache) renderSuiteBenchmarkView(state.suiteBenchCache);
      });
    });
  });
  document.getElementById("bench-table-filter").addEventListener("input", (e) => renderSuiteTable(e.target.value));

  // Investigator Review Actions
  document.getElementById("btn-log-escalate").addEventListener("click", async () => {
    if (!state.currentInspectMatchId) return;
    try {
      await apiJson(`/api/matches/${encodeURIComponent(state.currentInspectMatchId)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision: "ESCALATED_FOR_FIELD_AUDIT", notes: "Investigator flagged match evidence." }),
      });
      showToast("Disposition logged: Escalated for Field Review.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btn-log-benign").addEventListener("click", async () => {
    if (!state.currentInspectMatchId) return;
    try {
      await apiJson(`/api/matches/${encodeURIComponent(state.currentInspectMatchId)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision: "CONFIRMED_BENIGN", notes: "Investigator confirmed benign repeat." }),
      });
      showToast("Disposition logged: Confirmed Benign Repeat.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  setupPipelineFlow();
  setupSearchPage();
  setupComparisonTools();
  setupGraphZoomPan();
  observeReveals();
  loadDashboard();
});

function setupGraphZoomPan() {
  const svg = document.getElementById("claim-graph-svg");
  const applyVB = () => {
    const vb = state.graphViewBox;
    svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
  };
  const zoomBy = (factor) => {
    const vb = state.graphViewBox;
    const nw = Math.max(240, Math.min(2000, vb.w * factor));
    const nh = Math.max(150, Math.min(1300, vb.h * factor));
    vb.x += (vb.w - nw) / 2;
    vb.y += (vb.h - nh) / 2;
    vb.w = nw;
    vb.h = nh;
    applyVB();
  };
  document.getElementById("btn-graph-zoom-in").addEventListener("click", () => zoomBy(0.8));
  document.getElementById("btn-graph-zoom-out").addEventListener("click", () => zoomBy(1.25));
  document.getElementById("btn-graph-reset").addEventListener("click", () => {
    state.graphViewBox = { x: 0, y: 0, w: 860, h: 540 };
    applyVB();
  });

  svg.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 0.9 : 1.1);
    },
    { passive: false }
  );

  let dragging = false;
  let startPt = { x: 0, y: 0 };
  svg.addEventListener("mousedown", (e) => {
    if (e.target === svg || e.target.tagName === "rect") {
      dragging = true;
      startPt = { x: e.clientX, y: e.clientY };
    }
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const rect = svg.getBoundingClientRect();
    const scaleX = state.graphViewBox.w / Math.max(1, rect.width);
    const scaleY = state.graphViewBox.h / Math.max(1, rect.height);
    state.graphViewBox.x -= (e.clientX - startPt.x) * scaleX;
    state.graphViewBox.y -= (e.clientY - startPt.y) * scaleY;
    startPt = { x: e.clientX, y: e.clientY };
    applyVB();
  });
  window.addEventListener("mouseup", () => (dragging = false));
}

/* ---------------- PAGE 7: ACADEMIC PRESENTATION MODE ---------------- */
async function loadPresentation() {
  try {
    const res = await apiJson("/api/presentation");
    state.presSlides = res.slides || [];
    state.presClusterEdges = res.cluster_edges || [];
    renderPresentationSlide(Math.min(state.presIndex, Math.max(0, state.presSlides.length - 1)));
  } catch (err) {
    showToast(`Failed to load Presentation Mode: ${err.message}`, "error");
  }
}

function renderPresentationSlide(idx) {
  const slides = state.presSlides || [];
  const stage = document.getElementById("pres-stage");
  const pillsWrap = document.getElementById("pres-step-pills");
  if (!slides.length) {
    stage.innerHTML = `<div class="panel muted" style="text-align:center;padding:32px;">No presentation walkthrough slides found. Run scripts.seed_demo cleanly.</div>`;
    return;
  }

  state.presIndex = Math.max(0, Math.min(slides.length - 1, idx));
  const s = slides[state.presIndex];
  document.getElementById("pres-counter-label").textContent = `Case ${state.presIndex + 1} of ${slides.length} · ${s.case_id || ""}`;
  document.getElementById("btn-pres-prev").disabled = state.presIndex === 0;
  document.getElementById("btn-pres-next").disabled = state.presIndex === slides.length - 1;

  pillsWrap.innerHTML = slides
    .map(
      (sl, i) =>
        `<button class="pres-pill ${i === state.presIndex ? "active" : ""}" data-pres-idx="${i}">${i + 1}. ${escapeHtml(sl.category_label)}</button>`
    )
    .join("");
  pillsWrap.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => renderPresentationSlide(Number(b.dataset.presIdx)));
  });

  const shaSame = s.query_sha256 && s.candidate_sha256 ? (s.query_sha256 === s.candidate_sha256 ? "Identical (SHA-256 Match)" : "Distinct Hashes") : "Not available";
  const hasSpliceTrio = Boolean(s.donor_image_url && s.host_image_url);
  const effStatus = s.curator_status || s.status;

  let photoCardsHtml = "";
  if (hasSpliceTrio) {
    photoCardsHtml = `
      <div class="pres-compare-grid trio">
        <div class="pres-photo-card">
          <div class="img-panel-head"><span>1. Donor Source Image</span><span class="mono">${escapeHtml(s.donor_image_id)}</span></div>
          <div class="pres-photo-wrap"><img src="${s.donor_image_url}" alt="Donor Source" /></div>
        </div>
        <div class="pres-photo-card">
          <div class="img-panel-head"><span>2. Host Background Plot</span><span class="mono">${escapeHtml(s.host_image_id)}</span></div>
          <div class="pres-photo-wrap"><img src="${s.host_image_url}" alt="Host Background" /></div>
        </div>
        <div class="pres-photo-card">
          <div class="img-panel-head"><span>3. Spliced Query Composite</span><span class="mono">${escapeHtml(s.query_claim_id)}</span></div>
          <div class="pres-photo-wrap"><img src="${s.query_image_url}" alt="Spliced Query" /></div>
        </div>
      </div>
    `;
  } else {
    photoCardsHtml = `
      <div class="pres-compare-grid">
        <div class="pres-photo-card">
          <div class="img-panel-head"><span>Query Submission (${escapeHtml(s.query_claim_id || s.query_image_id)})</span><span class="mono">${s.query_width || "-"}×${s.query_height || "-"}</span></div>
          <div class="pres-photo-wrap"><img src="${s.query_image_url}" alt="Query Photograph" /></div>
        </div>
        <div class="pres-photo-card">
          <div class="img-panel-head"><span>Candidate / Reference (${escapeHtml(s.candidate_claim_id || s.candidate_image_id)})</span><span class="mono">${s.candidate_width || "-"}×${s.candidate_height || "-"}</span></div>
          <div class="pres-photo-wrap"><img src="${s.candidate_image_url}" alt="Candidate Photograph" /></div>
        </div>
      </div>
    `;
  }

  const clusterNoteHtml =
    s.category_key === "cluster_ring" && state.presClusterEdges.length
      ? `<div class="panel" style="padding:14px 16px;">
          <div class="panel-header" style="margin-bottom:8px;">
            <h3 class="panel-title">Connected Cluster Edges (Union-Find &amp; Tarjan Bridge Summary)</h3>
            <button class="btn btn-secondary btn-sm" id="btn-pres-open-graph">Inspect Interactive Graph →</button>
          </div>
          <div class="meta-strip">
            ${state.presClusterEdges
              .map(
                (ce) =>
                  `<span class="mono">${escapeHtml(ce.source_claim_id)} ↔ ${escapeHtml(ce.target_claim_id)} · <strong>${escapeHtml(String(ce.edge_strength).toUpperCase())}</strong>${ce.is_bridge ? " (BRIDGE)" : ""} · p=${fmtNum(ce.calibrated_probability, 3)}</span>`
              )
              .join("")}
          </div>
        </div>`
      : "";

  stage.innerHTML = `
    <div class="pres-hero">
      <div style="min-width:0;flex:1;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <span class="pair-case-id">${escapeHtml(s.case_id)}</span>
          <span class="tag">${escapeHtml(s.category_label)}</span>
          <span class="badge badge-candidate">${escapeHtml(s.provenance_label)}</span>
          ${statusBadgeHtml(effStatus, !!s.is_benign_repeat_suppressed)}
        </div>
        <h2 style="margin:0;font-size:20px;letter-spacing:-0.02em;">${escapeHtml(s.title)}</h2>
        <p class="muted" style="margin:4px 0 0;font-size:13px;">${escapeHtml(s.subtitle || "")}</p>
      </div>
      <div class="btn-row">
        <button class="btn btn-secondary btn-sm" id="btn-pres-full-inspect">Open Full Evidence Review →</button>
      </div>
    </div>

    ${photoCardsHtml}
    ${clusterNoteHtml}

    <div class="pres-info-grid">
      <div class="panel">
        <h3 class="panel-title" style="margin-bottom:8px;">Modification &amp; Dataset Provenance</h3>
        <p class="muted" style="margin:0 0 10px;font-size:12.5px;">${escapeHtml(s.explanation || "Not available")}</p>
        <div class="kv-row"><span class="kv-k">Source Dataset</span><span class="kv-v">${escapeHtml(s.source_dataset || "Not available")}</span></div>
        <div class="kv-row"><span class="kv-k">License</span><span class="kv-v">${escapeHtml(s.source_license || "Not available")}</span></div>
        <div class="kv-row"><span class="kv-k">Transform Key</span><span class="kv-v">${escapeHtml(s.transform_type || "Not available")}</span></div>
      </div>

      <div class="panel">
        <h3 class="panel-title" style="margin-bottom:8px;">Actual Computed Evidence</h3>
        <div class="kv-row"><span class="kv-k">SHA-256 Digest</span><span class="kv-v">${escapeHtml(shaSame)}</span></div>
        <div class="kv-row"><span class="kv-k">dHash / pHash Dist</span><span class="kv-v">${s.hash_distance ?? "Not available"}b / ${s.phash_distance ?? "Not available"}b</span></div>
        <div class="kv-row"><span class="kv-k">SSCD Global / Tile</span><span class="kv-v">${fmtNum(s.global_similarity, 3)} / ${fmtNum(s.best_tile_similarity, 3)} (${s.tile_votes ?? 0} votes)</span></div>
        <div class="kv-row"><span class="kv-k">ORB / SIFT Matches</span><span class="kv-v">${s.orb_matches ?? "Not available"} / ${s.sift_matches ?? "Not available"}</span></div>
        <div class="kv-row"><span class="kv-k">RANSAC Inliers</span><span class="kv-v">${s.ransac_inliers ?? "Not available"} (${fmtNum(s.inlier_ratio, 2)})</span></div>
        <div class="kv-row"><span class="kv-k">Model Prob / Verdict</span><span class="kv-v">${fmtNum(s.calibrated_probability, 3)} (${escapeHtml(s.status)})</span></div>
      </div>

      <div class="panel">
        <h3 class="panel-title" style="margin-bottom:8px;">Relevant Stages &amp; Expected Takeaway</h3>
        <div style="margin-bottom:10px;">
          <div class="subtle" style="font-size:11px;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:4px;">Pipeline Focus</div>
          <p style="margin:0;font-size:12.5px;color:var(--text-primary);">${escapeHtml(s.pipeline_expectation || "Not available")}</p>
        </div>
        <div>
          <div class="subtle" style="font-size:11px;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:4px;">Forensic Interpretation</div>
          <p style="margin:0;font-size:12.5px;color:var(--emerald);">${escapeHtml(s.evidence_takeaway || "Not available")}</p>
        </div>
      </div>
    </div>
  `;

  document.getElementById("btn-pres-full-inspect")?.addEventListener("click", () => openInspection(s.match_id));
  document.getElementById("btn-pres-open-graph")?.addEventListener("click", () => switchPage("graph"));
}
