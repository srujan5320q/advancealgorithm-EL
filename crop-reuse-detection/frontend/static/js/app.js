/* AgriVerify CV Frontend Application */

const PAGE_META = {
  dashboard: {
    title: "Overview Dashboard",
    subtitle: "Real-time database telemetry across 6-stage retrieval, geometric verification, and claim clustering",
  },
  search: {
    title: "Image Upload & Multi-Stage Search",
    subtitle: "Ingest claim photos, configure ANN index & verification budget policy, and inspect live retrieval",
  },
  matches: {
    title: "Verification Match Results",
    subtitle: "Full multi-stage evidence scores across hashing, 14-tile SSCD embeddings, ORB/SIFT, RANSAC, and fusion",
  },
  graph: {
    title: "Claim Relationship Graph & Clusters",
    subtitle: "Interactive Union-Find provisional/robust clusters and Tarjan fragile-bridge detection",
  },
  benchmarks: {
    title: "Research Experiments (E1–E6)",
    subtitle: "Executed experimental benchmarks with bootstrap CIs, CSV exports, and calibration analysis",
  },
  inspect: {
    title: "Image Pair Forensic Inspection",
    subtitle: "Side-by-side comparison, RANSAC inlier/outlier geometry, homography sanity, and metadata evidence",
  },
};

const state = {
  charts: {},
  matchesCache: [],
  graphData: null,
  graphMode: "provisional",
  graphViewBox: { x: 0, y: 0, w: 860, h: 520 },
  currentInspectMatchId: null,
};

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(digits);
}

function statusBadgeHtml(status, benignSuppressed = false) {
  let cls = "badge-candidate";
  if (status === "VERIFIED REUSE") cls = "badge-verified";
  else if (status === "WEAK EVIDENCE") cls = "badge-weak";
  else if (status === "REJECTED") cls = "badge-rejected";
  let html = `<span class="badge ${cls}">${status}</span>`;
  if (benignSuppressed) {
    html += ` <span class="badge badge-benign">BENIGN SUPPRESSED</span>`;
  }
  return html;
}

function switchPage(pageId) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageId));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageId}`));
  const meta = PAGE_META[pageId] || PAGE_META.dashboard;
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-subtitle").textContent = meta.subtitle;

  if (pageId === "dashboard") loadDashboard();
  else if (pageId === "search") loadIndexedImagesForSelect();
  else if (pageId === "matches") loadMatches();
  else if (pageId === "graph") loadGraph();
  else if (pageId === "benchmarks") loadBenchmarks();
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

/* ---------------- PAGE 1: DASHBOARD ---------------- */
async function loadDashboard() {
  try {
    const data = await apiJson("/api/dashboard");
    const m = data.metrics;
    document.getElementById("kpi-images").textContent = m.total_indexed_images;
    document.getElementById("kpi-claims").textContent = m.total_claims;
    document.getElementById("kpi-candidates").textContent = m.total_candidate_matches;
    document.getElementById("kpi-verified").textContent = m.verified_reuse_relationships;
    document.getElementById("kpi-weak").textContent = m.weak_evidence_cases;
    document.getElementById("kpi-prov").textContent = m.provisional_clusters;
    document.getElementById("kpi-robust").textContent = m.robust_clusters;
    document.getElementById("kpi-benign").textContent = m.benign_repeats_suppressed;

    const mi = data.model_info;
    const modelLabel = mi.is_sscd ? `SSCD (${mi.model_name}, ${mi.embedding_dim}-d)` : `Fallback (${mi.model_name})`;
    document.getElementById("sidebar-model-text").textContent = modelLabel;
    document.getElementById("model-badge").textContent = modelLabel;

    // Doughnut chart: status distribution
    destroyChart("status");
    state.charts.status = new Chart(document.getElementById("chart-status-dist"), {
      type: "doughnut",
      data: {
        labels: ["Verified Reuse", "Weak Evidence", "Rejected", "Benign Suppressed"],
        datasets: [
          {
            data: [m.verified_reuse_relationships, m.weak_evidence_cases, m.rejected_cases, m.benign_repeats_suppressed],
            backgroundColor: ["#059669", "#d97706", "#dc2626", "#64748b"],
          },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
    });

    // Bar chart: transform distribution
    destroyChart("transforms");
    const tList = data.transform_distribution || [];
    state.charts.transforms = new Chart(document.getElementById("chart-transform-dist"), {
      type: "bar",
      data: {
        labels: tList.map((t) => t.transform_type),
        datasets: [{ label: "Indexed Images", data: tList.map((t) => t.count), backgroundColor: "#0284c7" }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true } },
      },
    });

    // Recent verifications
    const tbody = document.getElementById("recent-verifications-body");
    tbody.innerHTML = "";
    (data.recent_verifications || []).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${r.match_id}</td>
        <td class="mono">${r.query_claim_id || r.query_image_id}</td>
        <td class="mono">${r.candidate_claim_id || r.candidate_image_id}</td>
        <td>${statusBadgeHtml(r.status, !!r.is_benign_repeat_suppressed)}</td>
        <td class="mono">${fmtNum(r.calibrated_probability, 3)}</td>
        <td class="mono">${r.ransac_inliers ?? "-"} (${fmtNum(r.inlier_ratio, 2)})</td>
        <td class="mono">${fmtNum(r.global_similarity, 3)}</td>
        <td class="mono">${r.policy_used} / ${r.ann_backend}</td>
        <td class="mono">${fmtNum(r.total_latency_ms, 1)} ms</td>
      `;
      tr.addEventListener("click", () => openInspection(r.match_id));
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Dashboard load error:", err);
  }
}

/* ---------------- PAGE 2: UPLOAD & SEARCH ---------------- */
async function loadIndexedImagesForSelect() {
  try {
    const data = await apiJson("/api/images?limit=200");
    const sel = document.getElementById("existing-image-select");
    sel.innerHTML = "";
    (data.images || []).forEach((img) => {
      const opt = document.createElement("option");
      opt.value = img.image_id;
      opt.textContent = `${img.claim_id || img.image_id} — ${img.filename} (${img.transform_type})`;
      sel.appendChild(opt);
    });
  } catch (err) {
    console.error(err);
  }
}

function showSearchStatus(msg, kind = "info") {
  const el = document.getElementById("search-status-banner");
  el.textContent = msg;
  el.className = `status-banner ${kind}`;
  el.classList.remove("hidden");
}

function renderSearchOutput(res) {
  const mini = document.getElementById("search-summary-metrics");
  mini.classList.remove("hidden");
  mini.innerHTML = `
    <div><span class="muted">Candidates</span><br><strong>${res.total_candidates_retrieved}</strong></div>
    <div><span class="muted">RANSAC Calls</span><br><strong>${res.ransac_calls}</strong></div>
    <div><span class="muted">Retrieval</span><br><strong>${res.retrieval_latency_ms} ms</strong></div>
    <div><span class="muted">Total Time</span><br><strong>${res.total_latency_ms} ms</strong></div>
  `;

  const container = document.getElementById("search-results-container");
  container.innerHTML = "";
  if (!res.results || res.results.length === 0) {
    container.innerHTML = `<p class="muted">No candidates cleared verification budget for this query.</p>`;
    return;
  }

  res.results.forEach((m) => {
    const card = document.createElement("div");
    card.className = "result-card";
    card.innerHTML = `
      <div class="result-card-top">
        <div>
          <strong class="mono">${m.candidate_claim_id || m.candidate_image_id}</strong>
          <span class="muted">(${m.candidate_filename || ""})</span>
        </div>
        <div>${statusBadgeHtml(m.status, m.is_benign_repeat_suppressed)}</div>
      </div>
      <div class="meta-strip">
        <span>Prob: <strong>${fmtNum(m.calibrated_probability, 3)}</strong></span>
        <span>dHash Dist: <strong>${m.hash_distance}</strong></span>
        <span>Global Sim: <strong>${fmtNum(m.global_similarity, 3)}</strong></span>
        <span>Tile Votes: <strong>${m.tile_votes}</strong></span>
        <span>RANSAC Inliers: <strong>${m.ransac_inliers}</strong> (${fmtNum(m.inlier_ratio, 2)})</span>
        <span>Sources: <span class="mono">${(m.retrieval_sources || []).join("+")}</span></span>
      </div>
      <div class="hint">${m.decision_notes || ""}</div>
      <div class="btn-row">
        <button class="btn btn-secondary btn-sm btn-inspect-match">Inspect Pair &amp; Keypoints</button>
      </div>
    `;
    card.querySelector(".btn-inspect-match").addEventListener("click", () => openInspection(m.match_id));
    container.appendChild(card);
  });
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

function setupSearchPage() {
  const fileInput = document.getElementById("file-input");
  const preview = document.getElementById("upload-preview");
  fileInput.addEventListener("change", () => {
    const files = fileInput.files;
    if (files.length === 1) {
      preview.src = URL.createObjectURL(files[0]);
      preview.classList.remove("hidden");
      document.getElementById("dropzone-label").innerHTML = `<strong>Selected:</strong> ${files[0].name}`;
    } else if (files.length > 1) {
      preview.classList.add("hidden");
      document.getElementById("dropzone-label").innerHTML = `<strong>Batch selected:</strong> ${files.length} files ready for ingestion`;
    }
  });

  async function submitFiles(runSearch) {
    const files = fileInput.files;
    if (!files || files.length === 0) {
      showSearchStatus("Please choose one or more JPEG/PNG photographs first.", "error");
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

      setSearchProgress(35);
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
      setSearchProgress(45);
      showSearchStatus("Extracting hashes, 14-tile SSCD embeddings, retrieving ANN candidates, and running RANSAC...", "info");
      try {
        const res = await apiJson("/api/search", { method: "POST", body: fd });
        setSearchProgress(100);
        showSearchStatus(`Completed search_run=${res.search_run_id} (${res.ransac_calls} RANSAC checks in ${res.total_latency_ms} ms).`, "success");
        renderSearchOutput(res);
        loadIndexedImagesForSelect();
      } catch (err) {
        setSearchProgress(null);
        showSearchStatus(err.message, "error");
      }
    } else {
      setSearchProgress(50);
      showSearchStatus("Indexing image into SQLite, BK-tree, and vector indexes...", "info");
      try {
        const res = await apiJson("/api/images", { method: "POST", body: fd });
        setSearchProgress(100);
        const cachedNote = res.image.embedding_cached ? " (SSCD embeddings reused from SHA-256 cache)" : "";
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
      showSearchStatus(`Search complete in ${res.total_latency_ms} ms.`, "success");
      renderSearchOutput(res);
    } catch (err) {
      showSearchStatus(err.message, "error");
    }
  });
}

/* ---------------- PAGE 3: MATCH RESULTS ---------------- */
async function loadMatches() {
  try {
    const data = await apiJson("/api/matches?limit=200");
    state.matchesCache = data.matches || [];
    renderMatchesTable();
  } catch (err) {
    console.error(err);
  }
}

function renderMatchesTable() {
  const filterVal = document.getElementById("match-status-filter").value;
  const tbody = document.getElementById("matches-table-body");
  tbody.innerHTML = "";

  const filtered = state.matchesCache.filter((m) => filterVal === "ALL" || m.status === filterVal);
  filtered.forEach((m) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${m.query_claim_id || m.query_image_id}</td>
      <td class="mono">${m.candidate_claim_id || m.candidate_image_id}</td>
      <td class="mono">${m.hash_distance}</td>
      <td class="mono">${fmtNum(m.global_similarity, 3)}</td>
      <td class="mono">${m.tile_votes} (${fmtNum(m.best_tile_similarity, 2)})</td>
      <td class="mono">${m.orb_matches} / ${m.sift_matches}</td>
      <td class="mono">${m.ransac_inliers}</td>
      <td class="mono">${fmtNum(m.inlier_ratio, 2)}</td>
      <td class="mono">${fmtNum(m.spatial_spread, 3)}</td>
      <td class="mono"><strong>${fmtNum(m.calibrated_probability, 3)}</strong></td>
      <td>${statusBadgeHtml(m.status, !!m.is_benign_repeat_suppressed)}</td>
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

/* ---------------- PAGE 4: CLAIM RELATIONSHIP GRAPH ---------------- */
async function loadGraph() {
  try {
    state.graphData = await apiJson("/api/clusters");
    renderClaimGraph();
  } catch (err) {
    console.error(err);
  }
}

function renderClaimGraph() {
  const data = state.graphData;
  if (!data) return;

  const svg = document.getElementById("claim-graph-svg");
  svg.innerHTML = "";
  const W = 860;
  const H = 520;

  const edges = state.graphMode === "robust" ? data.edges.filter((e) => e.edge_strength === "strong") : data.edges;
  const nodeIds = Array.from(new Set(data.nodes.map((n) => n.claim_id)));
  const nodeMap = {};
  data.nodes.forEach((n) => {
    nodeMap[n.claim_id] = n;
  });

  if (nodeIds.length === 0) {
    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", "50%");
    txt.setAttribute("y", "50%");
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", "#64748b");
    txt.textContent = "No verified cross-claim edges yet.";
    svg.appendChild(txt);
    return;
  }

  // Deterministic force-directed layout seeded in a circle
  const pos = {};
  nodeIds.forEach((id, i) => {
    const ang = (2 * Math.PI * i) / nodeIds.length;
    pos[id] = {
      x: W / 2 + Math.cos(ang) * 185,
      y: H / 2 + Math.sin(ang) * 160,
    };
  });

  for (let iter = 0; iter < 120; iter++) {
    const disp = {};
    nodeIds.forEach((id) => (disp[id] = { x: 0, y: 0 }));
    for (let i = 0; i < nodeIds.length; i++) {
      for (let j = i + 1; j < nodeIds.length; j++) {
        const u = nodeIds[i];
        const v = nodeIds[j];
        const dx = pos[u].x - pos[v].x;
        const dy = pos[u].y - pos[v].y;
        const dist = Math.max(18, Math.hypot(dx, dy));
        const rep = 3800 / (dist * dist);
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
      const attr = (dist - 125) * 0.08;
      disp[e.source_claim_id].x += (dx / dist) * attr;
      disp[e.source_claim_id].y += (dy / dist) * attr;
      disp[e.target_claim_id].x -= (dx / dist) * attr;
      disp[e.target_claim_id].y -= (dy / dist) * attr;
    });
    nodeIds.forEach((id) => {
      disp[id].x += (W / 2 - pos[id].x) * 0.02;
      disp[id].y += (H / 2 - pos[id].y) * 0.02;
      pos[id].x = Math.max(60, Math.min(W - 60, pos[id].x + Math.max(-18, Math.min(18, disp[id].x))));
      pos[id].y = Math.max(50, Math.min(H - 50, pos[id].y + Math.max(-18, Math.min(18, disp[id].y))));
    });
  }

  const ns = "http://www.w3.org/2000/svg";
  // Draw edges
  edges.forEach((e) => {
    const p1 = pos[e.source_claim_id];
    const p2 = pos[e.target_claim_id];
    if (!p1 || !p2) return;

    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", p1.x);
    line.setAttribute("y1", p1.y);
    line.setAttribute("x2", p2.x);
    line.setAttribute("y2", p2.y);
    line.setAttribute("stroke", e.is_bridge && e.edge_strength === "weak" ? "#f59e0b" : e.edge_strength === "strong" ? "#dc2626" : "#d97706");
    line.setAttribute("stroke-width", e.edge_strength === "strong" ? "4" : "2.5");
    if (e.edge_strength === "weak") {
      line.setAttribute("stroke-dasharray", "6,5");
    }
    line.style.cursor = "pointer";
    line.addEventListener("click", () => {
      document.getElementById("graph-selection-detail").innerHTML = `
        <strong>Relationship Edge:</strong> <span class="mono">${e.source_claim_id} ↔ ${e.target_claim_id}</span><br/>
        <strong>Strength:</strong> ${e.edge_strength.toUpperCase()} ${e.is_bridge ? "⚠️ <b>TARJAN BRIDGE</b>" : ""}<br/>
        <strong>Calibrated Prob:</strong> ${fmtNum(e.calibrated_probability, 3)} | <strong>Inlier Ratio:</strong> ${fmtNum(e.inlier_ratio, 2)}<br/>
        <strong>Supporting Image Pairs:</strong> ${e.supporting_pairs_count}<br/>
        <div style="margin-top:8px;">
          <button class="btn btn-primary btn-sm" onclick="openInspection('${e.match_id}')">Inspect Supporting Image Pair</button>
        </div>
      `;
    });
    svg.appendChild(line);

    if (e.is_bridge) {
      const mx = (p1.x + p2.x) / 2;
      const my = (p1.y + p2.y) / 2;
      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", mx);
      lbl.setAttribute("y", my - 6);
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("font-size", "10");
      lbl.setAttribute("font-weight", "bold");
      lbl.setAttribute("fill", "#b45309");
      lbl.textContent = "BRIDGE";
      svg.appendChild(lbl);
    }
  });

  // Draw nodes
  nodeIds.forEach((cid) => {
    const p = pos[cid];
    const g = document.createElementNS(ns, "g");
    g.style.cursor = "pointer";

    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", p.x);
    circle.setAttribute("cy", p.y);
    circle.setAttribute("r", "18");
    circle.setAttribute("fill", "#0f172a");
    circle.setAttribute("stroke", "#10b981");
    circle.setAttribute("stroke-width", "3");

    const text = document.createElementNS(ns, "text");
    text.setAttribute("x", p.x);
    text.setAttribute("y", p.y + 30);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("font-size", "11");
    text.setAttribute("font-weight", "600");
    text.setAttribute("fill", "#0f172a");
    text.textContent = cid;

    g.appendChild(circle);
    g.appendChild(text);
    g.addEventListener("click", async () => {
      try {
        const info = await apiJson(`/api/claims/${encodeURIComponent(cid)}`);
        const c = info.claim;
        document.getElementById("graph-selection-detail").innerHTML = `
          <strong>Claim:</strong> <span class="mono">${c.claim_id}</span><br/>
          <strong>Farmer:</strong> <span class="mono">${c.farmer_id || "-"}</span> | <strong>Plot:</strong> <span class="mono">${c.plot_id || "-"}</span><br/>
          <strong>Crop / Season:</strong> ${c.crop_type || "-"} / ${c.season || "-"}<br/>
          <strong>Location:</strong> ${c.location || "-"}<br/>
          <strong>Indexed Photos:</strong> ${info.images.length} | <strong>Graph Edges:</strong> ${info.edges.length}
        `;
      } catch (err) {
        console.error(err);
      }
    });
    svg.appendChild(g);
  });

  // Render cluster lists
  const renderClusterList = (containerId, list) => {
    const box = document.getElementById(containerId);
    box.innerHTML = "";
    if (!list || list.length === 0) {
      box.innerHTML = `<p class="muted">None</p>`;
      return;
    }
    list.forEach((cl) => {
      const div = document.createElement("div");
      div.className = "cluster-item";
      div.innerHTML = `
        <div style="display:flex;justify-content:space-between;">
          <strong class="mono">${cl.cluster_id}</strong>
          <span>${cl.size} claims ${cl.is_fragile ? '<span class="badge badge-weak">FRAGILE BRIDGE</span>' : ""}</span>
        </div>
        <div class="mono" style="margin-top:4px;color:#334155;">${cl.members.join(", ")}</div>
        <div class="hint">Avg Prob: ${fmtNum(cl.avg_probability, 3)} | Min Prob: ${fmtNum(cl.min_probability, 3)}</div>
      `;
      box.appendChild(div);
    });
  };
  renderClusterList("provisional-clusters-list", data.provisional_clusters);
  renderClusterList("robust-clusters-list", data.robust_clusters);
}

/* ---------------- PAGE 5: RESEARCH & BENCHMARKS ---------------- */
async function loadBenchmarks() {
  try {
    const data = await apiJson("/api/benchmark");
    const exps = data.experiments || {};

    // CSV download buttons
    const csvDiv = document.getElementById("csv-download-links");
    csvDiv.innerHTML = "";
    (data.csv_files || []).forEach((fname) => {
      const a = document.createElement("a");
      a.href = `/api/benchmark/csv/${encodeURIComponent(fname)}`;
      a.className = "btn btn-secondary btn-sm";
      a.textContent = `CSV: ${fname}`;
      csvDiv.appendChild(a);
    });

    // Metadata strip
    const firstRun = Object.values(exps)[0];
    if (firstRun) {
      const ds = firstRun.dataset_summary || {};
      const hw = firstRun.hardware_info || {};
      document.getElementById("benchmark-meta").innerHTML = `
        <span><strong>Dataset:</strong> ${ds.dataset_name || "Synthetic Benchmark"} (Synthetic=${ds.is_synthetic})</span>
        <span><strong>Images:</strong> ${ds.total_images || "-"} (Splits: ${JSON.stringify(ds.splits || {})})</span>
        <span><strong>CPU / RAM:</strong> ${hw.cpu_count_logical || "-"} threads, ${hw.ram_total_gb || "-"} GB</span>
        <span><strong>Seed:</strong> ${firstRun.seed}</span>
        <span class="muted">${ds.limitations || ""}</span>
      `;
    }

    // Populate table
    const tbody = document.getElementById("benchmark-table-body");
    tbody.innerHTML = "";
    Object.entries(exps).forEach(([expName, expObj]) => {
      (expObj.results || []).forEach((r) => {
        const tr = document.createElement("tr");
        const ciStr = r.ci_low !== null && r.ci_high !== null ? `[${fmtNum(r.ci_low, 3)}, ${fmtNum(r.ci_high, 3)}]` : "-";
        tr.innerHTML = `
          <td><strong>${expName}</strong></td>
          <td class="mono">${r.method_name}</td>
          <td class="mono">${r.metric_name}</td>
          <td class="mono"><strong>${fmtNum(r.metric_value, 4)}</strong></td>
          <td class="mono">${ciStr}</td>
          <td class="mono">${JSON.stringify(r.extra || {})}</td>
        `;
        tbody.appendChild(tr);
      });
    });

    renderBenchmarkCharts(exps);
  } catch (err) {
    console.error("Benchmark load error:", err);
  }
}

function renderBenchmarkCharts(exps) {
  // E1: Crop Robustness
  if (exps.E1) {
    destroyChart("e1");
    const crops = ["100%", "80%", "50%", "25%", "10%"];
    const methods = [
      { key: "1_vec", label: "Global (1 vec)", color: "#dc2626" },
      { key: "5_tiles", label: "5-Tile Grid", color: "#d97706" },
      { key: "14_tiles", label: "14-Tile Grid", color: "#059669" },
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
          tension: 0.2,
          data: crops.map((c) => {
            const found = r5.find((x) => x.method_name === m.key && x.extra?.crop_fraction === c);
            return found ? found.metric_value : null;
          }),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } } },
    });
  }

  // E2: ANN Latency across sizes
  if (exps.E2) {
    destroyChart("e2");
    const sizes = [250, 1000, 4000, 10000];
    const methods = [
      { key: "exact", label: "Exact", color: "#334155" },
      { key: "lsh", label: "Custom LSH", color: "#d97706" },
      { key: "hnsw", label: "FAISS HNSW", color: "#059669" },
      { key: "ivfpq", label: "FAISS IVF-PQ", color: "#0284c7" },
    ];
    const lats = (exps.E2.results || []).filter((r) => r.metric_name === "p50_latency_ms");
    state.charts.e2 = new Chart(document.getElementById("chart-e2"), {
      type: "line",
      data: {
        labels: sizes.map(String),
        datasets: methods.map((m) => ({
          label: m.label,
          borderColor: m.color,
          data: sizes.map((s) => {
            const f = lats.find((x) => x.method_name === m.key && x.extra?.dataset_size === s);
            return f ? f.metric_value : null;
          }),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { title: { display: true, text: "p50 Latency (ms)" } } } },
    });
  }

  // E3: Verification Budget (RANSAC calls vs Copy Recall)
  if (exps.E3) {
    destroyChart("e3");
    const rows = exps.E3.results || [];
    const policies = Array.from(new Set(rows.map((r) => r.method_name)));
    const pts = policies.map((p) => {
      const rec = rows.find((r) => r.method_name === p && r.metric_name === "copy_recall")?.metric_value || 0;
      const calls = rows.find((r) => r.method_name === p && r.metric_name === "avg_ransac_calls")?.metric_value || 0;
      return { x: calls, y: rec, label: p };
    });
    state.charts.e3 = new Chart(document.getElementById("chart-e3"), {
      type: "scatter",
      data: {
        datasets: [{ label: "Budget Policies (x=RANSAC Calls, y=Copy Recall)", data: pts, backgroundColor: "#059669", pointRadius: 6 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          tooltip: {
            callbacks: { label: (ctx) => `${ctx.raw.label}: calls=${ctx.raw.x}, recall=${ctx.raw.y}` },
          },
        },
        scales: {
          x: { title: { display: true, text: "Avg RANSAC Calls" } },
          y: { min: 0, max: 1.05, title: { display: true, text: "Verified Copy Recall" } },
        },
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
          { label: "Precision", data: methods.map((m) => getVal(m, "precision")), backgroundColor: "#059669" },
          { label: "Recall", data: methods.map((m) => getVal(m, "recall")), backgroundColor: "#0284c7" },
          { label: "F1", data: methods.map((m) => getVal(m, "f1")), backgroundColor: "#d97706" },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } } },
    });
  }

  // E5: Cluster Contamination
  if (exps.E5) {
    destroyChart("e5");
    const rates = [0, 1, 2, 5, 10];
    const methods = [
      { key: "Plain_Union_Find", label: "Plain Union-Find", color: "#dc2626" },
      { key: "Bridge_Aware_Two_Level", label: "Bridge-Aware Two-Level", color: "#059669" },
      { key: "Recompute_BFS", label: "Recompute-BFS", color: "#0284c7" },
    ];
    const contams = (exps.E5.results || []).filter((r) => r.metric_name === "cluster_contamination");
    state.charts.e5 = new Chart(document.getElementById("chart-e5"), {
      type: "line",
      data: {
        labels: rates.map((r) => `${r}%`),
        datasets: methods.map((m) => ({
          label: m.label,
          borderColor: m.color,
          data: rates.map((rt) => {
            const f = contams.find((x) => x.method_name === m.key && x.extra?.false_edge_rate_pct === rt);
            return f ? f.metric_value : null;
          }),
        })),
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } } },
    });
  }

  // E6: Ablation Study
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
          { label: "Precision", data: variants.map((m) => getVal(m, "precision")), backgroundColor: "#059669" },
          { label: "Recall", data: variants.map((m) => getVal(m, "recall")), backgroundColor: "#0284c7" },
          { label: "F1", data: variants.map((m) => getVal(m, "f1")), backgroundColor: "#f59e0b" },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05 } } },
    });
  }
}

/* ---------------- PAGE 6: PAIR INSPECTION ---------------- */
async function openInspection(matchId) {
  switchPage("inspect");
  try {
    const d = await apiJson(`/api/matches/${encodeURIComponent(matchId)}`);
    state.currentInspectMatchId = matchId;
    document.getElementById("inspect-empty-state").classList.add("hidden");
    document.getElementById("inspect-content").classList.remove("hidden");

    document.getElementById("insp-title").textContent = `Match ${d.match_id}: ${d.query_claim_id || d.query_image_id} ↔ ${d.candidate_claim_id || d.candidate_image_id}`;
    document.getElementById("insp-notes").textContent = d.decision_notes || "";
    const badge = document.getElementById("insp-status-badge");
    badge.outerHTML = statusBadgeHtml(d.status, !!d.is_benign_repeat_suppressed).replace('class="badge', 'id="insp-status-badge" class="badge');

    document.getElementById("insp-q-meta").textContent = `${d.query_filename} (${d.query_width}x${d.query_height})`;
    document.getElementById("insp-c-meta").textContent = `${d.candidate_filename} (${d.candidate_width}x${d.candidate_height})`;
    document.getElementById("insp-q-img").src = d.query_image_url;
    document.getElementById("insp-c-img").src = d.candidate_image_url;
    document.getElementById("insp-vis-img").src = d.visualization_url;
    document.getElementById("btn-export-dossier").href = `/api/matches/${encodeURIComponent(matchId)}/export`;

    const kv = [
      ["Calibrated Probability", fmtNum(d.calibrated_probability, 4)],
      ["Decision Threshold", fmtNum(d.threshold_used, 3)],
      ["dHash Distance", `${d.hash_distance} bits`],
      ["pHash Distance", `${d.phash_distance} bits`],
      ["Global Cosine Sim", fmtNum(d.global_similarity, 4)],
      ["Best Tile Sim / Votes", `${fmtNum(d.best_tile_similarity, 4)} (${d.tile_votes} votes)`],
      ["ORB Matches / Inliers", `${d.orb_matches} / ${d.orb_inliers}`],
      ["SIFT Matches / Inliers", `${d.sift_matches} / ${d.sift_inliers}`],
      ["RANSAC Inliers & Ratio", `${d.ransac_inliers} (${fmtNum(d.inlier_ratio, 3)})`],
      ["Spatial Spread & Hull", `${fmtNum(d.spatial_spread, 4)} / ${fmtNum(d.convex_hull_ratio, 4)}`],
      ["Scale & Rotation", `${fmtNum(d.estimated_scale, 3)}x, ${fmtNum(d.estimated_rotation_deg, 1)}°`],
      ["Transform Sanity", d.transform_sane ? "PASS (Sane)" : "FAIL (Degenerate/Rejected)"],
    ];
    document.getElementById("insp-metrics-grid").innerHTML = kv
      .map(([k, v]) => `<div class="kv-row"><span class="kv-k">${k}</span><span class="kv-v mono">${v}</span></div>`)
      .join("");

    const mf = d.metadata_flags || {};
    const mKv = [
      ["Query Farmer / Plot", `${d.query_farmer_id || "-"} / ${d.query_plot_id || "-"}`],
      ["Candidate Farmer / Plot", `${d.candidate_farmer_id || "-"} / ${d.candidate_plot_id || "-"}`],
      ["Exact SHA-256 Match", mf.exact_sha256_match ? "YES" : "No"],
      ["Query Camera", d.query_camera || "Unavailable"],
      ["Candidate Camera", d.candidate_camera || "Unavailable"],
      ["Same Camera Model", mf.same_camera_model ? "Yes" : "No"],
      ["Query EXIF Time", d.query_timestamp || "Unavailable"],
      ["Candidate EXIF Time", d.candidate_timestamp || "Unavailable"],
      ["Benign Same-Plot Repeat", mf.is_benign_same_plot_repeat ? "YES (Suppressed)" : "No"],
      ["Pipeline Latency", `${fmtNum(d.total_latency_ms, 1)} ms (${d.policy_used} / ${d.ann_backend})`],
    ];
    document.getElementById("insp-metadata-grid").innerHTML = mKv
      .map(([k, v]) => `<div class="kv-row"><span class="kv-k">${k}</span><span class="kv-v mono">${v}</span></div>`)
      .join("");

    // Feature contributions chart
    destroyChart("inspContribs");
    const contribs = (d.feature_contributions || []).slice(0, 10);
    state.charts.inspContribs = new Chart(document.getElementById("chart-insp-contribs"), {
      type: "bar",
      data: {
        labels: contribs.map((c) => c.feature),
        datasets: [
          {
            label: "Log-Odds Contribution",
            data: contribs.map((c) => c.contribution),
            backgroundColor: contribs.map((c) => (c.contribution >= 0 ? "#059669" : "#dc2626")),
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });
  } catch (err) {
    console.error(err);
  }
}

window.openInspection = openInspection;

/* ---------------- INIT ---------------- */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  document.getElementById("btn-refresh-all").addEventListener("click", () => {
    const active = document.querySelector(".nav-item.active")?.dataset.page || "dashboard";
    switchPage(active);
  });

  document.getElementById("btn-rebuild-index").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/indexes/rebuild", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ann_backend: "exact", tile_count: 14 }),
      });
      alert(`Indexes rebuilt: ${res.hashes_indexed} hashes, ${res.global_vectors} global, ${res.tile_vectors} tile vectors.`);
    } catch (err) {
      alert(`Rebuild failed: ${err.message}`);
    }
  });

  document.getElementById("match-status-filter").addEventListener("change", renderMatchesTable);

  document.getElementById("btn-view-provisional").addEventListener("click", () => {
    state.graphMode = "provisional";
    document.getElementById("btn-view-provisional").className = "btn btn-primary";
    document.getElementById("btn-view-robust").className = "btn btn-secondary";
    renderClaimGraph();
  });

  document.getElementById("btn-view-robust").addEventListener("click", () => {
    state.graphMode = "robust";
    document.getElementById("btn-view-robust").className = "btn btn-primary";
    document.getElementById("btn-view-provisional").className = "btn btn-secondary";
    renderClaimGraph();
  });

  document.getElementById("btn-log-escalate").addEventListener("click", async () => {
    if (!state.currentInspectMatchId) return;
    await apiJson(`/api/matches/${encodeURIComponent(state.currentInspectMatchId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision: "ESCALATED_FOR_FIELD_AUDIT", notes: "Investigator flagged match evidence." }),
    });
    alert("Action logged: Escalated for Field Review.");
  });

  document.getElementById("btn-log-benign").addEventListener("click", async () => {
    if (!state.currentInspectMatchId) return;
    await apiJson(`/api/matches/${encodeURIComponent(state.currentInspectMatchId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision: "CONFIRMED_BENIGN", notes: "Investigator confirmed benign repeat." }),
    });
    alert("Action logged: Confirmed Benign.");
  });

  setupSearchPage();
  setupGraphZoomPan();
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
    const nw = Math.max(220, Math.min(2000, vb.w * factor));
    const nh = Math.max(140, Math.min(1300, vb.h * factor));
    vb.x += (vb.w - nw) / 2;
    vb.y += (vb.h - nh) / 2;
    vb.w = nw;
    vb.h = nh;
    applyVB();
  };
  document.getElementById("btn-graph-zoom-in").addEventListener("click", () => zoomBy(0.8));
  document.getElementById("btn-graph-zoom-out").addEventListener("click", () => zoomBy(1.25));
  document.getElementById("btn-graph-reset").addEventListener("click", () => {
    state.graphViewBox = { x: 0, y: 0, w: 860, h: 520 };
    applyVB();
  });

  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoomBy(e.deltaY < 0 ? 0.9 : 1.1);
  }, { passive: false });

  let dragging = false;
  let startPt = { x: 0, y: 0 };
  svg.addEventListener("mousedown", (e) => {
    if (e.target === svg) {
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
  window.addEventListener("mouseup", () => {
    dragging = false;
  });
}
