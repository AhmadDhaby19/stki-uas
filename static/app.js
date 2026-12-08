// Frontend pencarian: dua edisi berdampingan (BM25 vs mode terpilih).
const $ = (id) => document.getElementById(id);

// Safe access: return element or null if not found
function S(id) { const r = $(id); return r; }

const MODE_LABELS = {
  twostage: "Peringkat dua tahap",
  bm25: "Peringkat BM25",
  semantic: "Peringkat dense penuh",
};

const EXAMPLES = [
  "kebijakan suku bunga bank sentral The Fed",
  "target harga dari analis sekuritas",
  "peluncuran produk terbaru perusahaan",
  "pembagian dividen emiten saham",
  "nilai tukar rupiah terhadap dolar",
];

const MODE_SHORT = {
  twostage: "Dua tahap",
  bm25: "BM25 saja",
  semantic: "Dense penuh",
};

let mode = "twostage";
let lastQuery = "";
let searchSeq = 0;
let filterTimer = null;
let latencyHistory = [];

function esc(s) {
  if (s == null) return "";
  return String(s).replace(/[&<>]/g, function (c) {
    if (c === "&") return "&";
    if (c === "<") return "<";
    if (c === ">") return ">";
    return c;
  });
}

function highlight(text, query) {
  const words = query.toLowerCase().split(/\s+/).filter((w) => w.length > 2);
  let out = esc(text);
  for (const w of words) {
    const re = new RegExp("(" + w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "gi");
    out = out.replace(re, "<mark>$1</mark>");
  }
  return out;
}

function pad(n) {
  return n < 10 ? "0" + n : String(n);
}

function deltaBadge(delta) {
  if (delta === null || delta === undefined) return "";
  if (delta > 0) return '<span class="delta up" title="naik ' + delta + ' peringkat" aria-label="naik ' + delta + ' peringkat">&#9657;' + delta + "</span>";
  if (delta < 0) return '<span class="delta down" title="turun ' + Math.abs(delta) + ' peringkat" aria-label="turun ' + Math.abs(delta) + ' peringkat">&#9667;' + Math.abs(delta) + "</span>";
  return '<span class="delta same" title="peringkat tetap" aria-label="peringkat tetap">=</span>';
}

function scoreLine(d, kind) {
  if (kind === "bm25") {
    return "<span>Skor BM25 <b>" + Number(d.score).toFixed(3) + "</b></span>";
  }
  const scores = [];
  if (d.bm25_norm !== null && d.bm25_norm !== undefined) scores.push("<span>BM25 norm <b>" + d.bm25_norm.toFixed(3) + "</b></span>");
  if (d.sem_norm !== null && d.sem_norm !== undefined) scores.push("<span>Semantik <b>" + d.sem_norm.toFixed(3) + "</b></span>");
  scores.push("<span>Gabungan <b>" + Number(d.score).toFixed(3) + "</b></span>");
  return scores.join("");
}

function renderHit(d, rank, query, opts) {
  const delta = opts.showDelta ? deltaBadge(d.rank_delta) : "";
  const movedUp = opts.showDelta && d.rank_delta > 0;
  const meta = ["ID " + d.id, d.source, d.topic ? "Topik: " + d.topic : null].filter(Boolean).join(" · ");

  return (
    '<article class="hit' + (movedUp ? " moved-up" : "") + '">' +
      '<div class="hit-rank">' +
        '<span class="rank-n">' + pad(rank) + "</span>" + delta +
      "</div>" +
      '<div class="hit-body">' +
        "<h3><button class=\"hit-title\" type=\"button\" data-id=\"" + d.id + "\">" +
          esc(d.title) +
        "</button></h3>" +
        '<p class="meta">' + esc(meta) + "</p>" +
        '<p class="snippet">' + highlight(d.text, query) + "</p>" +
        '<p class="scores">' + scoreLine(d, opts.kind) + "</p>" +
      "</div>" +
    "</article>"
  );
}

function renderColumn(el, results, query, opts) {
  if (!results || results.length === 0) {
    el.innerHTML = '<p class="meta" style="padding:16px 0">Tidak ada dokumen pada daftar ini.</p>';
    return;
  }
  el.innerHTML = results.map((d, i) => renderHit(d, i + 1, query, opts)).join("");
  for (const btn of el.querySelectorAll(".hit-title")) {
    btn.addEventListener("click", () => openDoc(parseInt(btn.getAttribute("data-id"), 10)));
  }
}

let lastResults = [];

function openDoc(docId) {
  const d = lastResults.find((x) => x.id === docId);
  if (!d) return;
  const t = S("doc-title");
  const m = S("doc-meta");
  const txt = S("doc-text");
  if (t) t.textContent = d.title;
  if (m) m.textContent = ["ID " + d.id, d.source, d.topic ? "Topik: " + d.topic : null].filter(Boolean).join(" · ");
  if (txt) txt.textContent = d.text;

  const rows = [];
  if (d.bm25_rank !== null && d.bm25_rank !== undefined) rows.push(["Peringkat BM25 awal", "#" + d.bm25_rank]);
  if (d.bm25_norm !== null && d.bm25_norm !== undefined) rows.push(["Skor BM25 ternormalisasi", d.bm25_norm.toFixed(4)]);
  if (d.sem_norm !== null && d.sem_norm !== undefined) rows.push(["Cosine semantik", d.sem_norm.toFixed(4)]);
  rows.push(["Skor gabungan", Number(d.score).toFixed(4)]);
  const s = S("doc-scores");
  if (s) s.innerHTML = rows.map((r) => "<div><dt>" + esc(r[0]) + "</dt><dd>" + esc(r[1]) + "</dd></div>").join("");

  const dlg = S("doc-dialog");
  if (dlg) dlg.showModal();
}

function showState(kind, html) {
  const el = S("state");
  if (!el) return;
  el.className = "state" + (kind === "error" ? " error" : "");
  if (el) { el.innerHTML = html; el.hidden = false; }
}

function hideState() {
  const el = S("state");
  if (el) el.hidden = true;
}

function setOptionsOpen(open) {
  const btn = S("opts-btn");
  const panel = S("search-options");
  if (!btn || !panel) return;
  btn.setAttribute("aria-expanded", open ? "true" : "false");
  panel.hidden = !open;
}

function updateOptionsSummary() {
  const el = S("opts-summary");
  if (!el) return;
  el.textContent =
    MODE_SHORT[mode] + " · " + S("k").value + " kandidat · " + S("n").value + " hasil";
}

// Filter langsung menjalankan ulang pencarian tanpa menekan tombol Cari.
function searchFromFilters() {
  if (filterTimer) {
    clearTimeout(filterTimer);
    filterTimer = null;
  }
  const qEl = S("q");
  const q = qEl ? qEl.value.trim() : "";
  const target = q || lastQuery;
  if (!target) return;
  doSearch(target);
}

function scheduleFilterSearch() {
  clearTimeout(filterTimer);
  filterTimer = setTimeout(searchFromFilters, 300);
}

function renderLatencyHistory() {
  const el = S("t-history");
  if (!el || latencyHistory.length === 0) return;
  const max = Math.max.apply(null, latencyHistory.concat([1]));
  el.innerHTML = latencyHistory
    .map(function (v, i) {
      const h = Math.max(2, Math.round((v / max) * 14));
      const latest = i === latencyHistory.length - 1 ? ' class="latest"' : "";
      return "<i" + latest + ' style="height:' + h + 'px" title="' + v.toFixed(1) + ' ms"></i>';
    })
    .join("");
  el.setAttribute("aria-label", "Latensi pencarian terakhir: " + latencyHistory.map(function (v) { return v.toFixed(1); }).join(", ") + " ms");
  const cell = S("t-hist-cell");
  if (cell) cell.hidden = false;
}

function showLoading() {
  showState(
    "loading",
    '<h2>Menelusuri korpus</h2>' +
      '<div class="loading" style="margin-top:12px"><span>Menghitung BM25 dan cosine Top-K</span><span class="track"></span></div>'
  );
  const res = S("results");
  if (res) res.classList.add("is-busy");
  res?.setAttribute("aria-busy", "true");
}

function setBusy(busy) {
  const btn = S("btn");
  if (btn) btn.disabled = busy;
  const sf = S("search-form");
  if (sf) sf.setAttribute("aria-busy", busy ? "true" : "false");
}

async function callApi(path, body) {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = "Permintaan gagal (" + r.status + ")";
    try {
      const d = await r.json();
      if (d.detail) msg = typeof d.detail === "string" ? d.detail : "Permintaan ditolak server";
    } catch (e) { /* respons tanpa JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

async function doSearch(query) {
  const qEl = S("q");
  if (!qEl) return;
  const q = (query === undefined ? qEl.value : query).trim();
  if (!q) {
    showState("error", "<h2>Kueri masih kosong</h2><p>Tulis kata kunci dulu, misalnya nama topik atau emiten.</p>");
    const qf = S("q");
    if (qf) qf.focus();
    return;
  }
  if (query !== undefined) qEl.value = q;

  lastQuery = q;
  const seq = ++searchSeq;
  const kEl = S("k");
  const k = kEl ? parseInt(kEl.value, 10) : 50;
  const nEl = S("n");
  const topN = nEl ? parseInt(nEl.value, 10) : 10;
  const alphaEl = S("a");
  const alpha = alphaEl ? parseFloat(alphaEl.value) : 0.5;
  const stemEl = S("stem");
  const stem = stemEl ? stemEl.checked : false;

  syncUrl(q);
  setBusy(true);
  showLoading();
  const rhEl = S("rerank-h");
  if (rhEl) rhEl.textContent = MODE_LABELS[mode];
  const baseCol = S("base-col");
  if (baseCol) baseCol.hidden = mode === "bm25";
  const resEl = S("results");
  if (resEl) resEl.classList.toggle("is-single", mode === "bm25");

  try {
    const body = { query: q, k: k, top_n: topN, alpha: alpha, stem: stem };
    const primary = await callApi("/api/search", Object.assign({ mode: mode }, body));
    const base = mode === "bm25" ? primary : await callApi("/api/search", Object.assign({ mode: "bm25" }, body));

    if (seq !== searchSeq) return;

    const results = primary.results || [];
    if (mode === "twostage") {
      results.forEach((d, i) => {
        d.rank_delta = d.bm25_rank === null || d.bm25_rank === undefined ? null : d.bm25_rank - (i + 1);
      });
    }
    lastResults = results;

    const bcEl = S("base-count");
    if (bcEl) bcEl.textContent = (base.results || []).length + " dokumen";
    const rcEl = S("rerank-count");
    if (rcEl) rcEl.textContent = results.length + " dokumen";

    const cb25 = S("col-bm25");
    const ct = S("col-two");
    if (cb25) renderColumn(cb25, base.results, q, { showDelta: false, kind: "bm25" });
    if (ct) renderColumn(ct, results, q, { showDelta: mode === "twostage", kind: mode === "bm25" ? "bm25" : "mode" });

    const ttEl = S("t-total");
    if (ttEl) ttEl.textContent = primary.timings.total_ms.toFixed(1);
    const ts1El = S("t-s1");
    if (ts1El) ts1El.textContent = primary.timings.stage1_ms.toFixed(1);
    const ts2El = S("t-s2");
    if (ts2El) ts2El.textContent = primary.timings.stage2_ms.toFixed(1);
    const tcEl = S("t-cand");
    if (tcEl) tcEl.textContent = primary.timings.candidates;
    const trEl = S("t-rss");
    if (trEl) trEl.textContent = primary.timings.rss_mb !== undefined ? primary.timings.rss_mb : "-";

    latencyHistory.push(primary.timings.total_ms);
    if (latencyHistory.length > 12) latencyHistory.shift();
    renderLatencyHistory();

    const telEl = S("telemetry");
    if (telEl) telEl.hidden = false;
    const rssnEl = S("rss-note");
    if (rssnEl) rssnEl.hidden = false;

    hideState();
    if (resEl) { resEl.hidden = false; resEl.classList.remove("is-busy"); resEl.removeAttribute("aria-busy"); }
  } catch (e) {
    if (seq !== searchSeq) return;
    const resEl = S("results");
    if (resEl) { resEl.hidden = true; resEl.classList.remove("is-busy"); resEl.removeAttribute("aria-busy"); }
    const telEl = S("telemetry");
    if (telEl) telEl.hidden = true;
    const rssnEl = S("rss-note");
    if (rssnEl) rssnEl.hidden = true;
    showState(
      "error",
      "<h2>Pencarian gagal</h2><p>" + esc(e.message) + "</p>" +
        '<div class="actions"><button class="btn" type="button" id="retry">Coba lagi</button></div>'
    );
    const retry = S("retry");
    if (retry) retry.addEventListener("click", () => doSearch(lastQuery));
  } finally {
    if (seq === searchSeq) setBusy(false);
  }
}

function renderExamples() {
  const exEl = S("examples");
  if (!exEl) return;
  exEl.innerHTML = EXAMPLES.map(
    (q) => '<button class="chip" type="button" data-q="' + esc(q) + '">' + esc(q) + "</button>"
  ).join("");
  for (const btn of exEl.querySelectorAll(".chip")) {
    btn.addEventListener("click", () => doSearch(btn.getAttribute("data-q")));
  }
}

async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    if (!r.ok) return;
    const d = await r.json();
    if (typeof d.docs === "number") {
      const n = new Intl.NumberFormat("id-ID").format(d.docs);
      const ccEl = S("corpus-count");
      if (ccEl) ccEl.textContent = n;
    }
  } catch (e) {
    // Angka awal tetap 3.000 dari korpus yang dikirim; biarkan bila endpoint tidak siap.
  }
}

async function loadQueryCount() {
  try {
    const r = await fetch("/api/qrels/coverage");
    if (!r.ok) return;
    const d = await r.json();
    if (typeof d.total_queries === "number") {
      const tqEl = S("tick-queries");
      if (tqEl) tqEl.textContent = d.total_queries + " kueri";
    }
  } catch (e) {
    const tqEl = S("tick-queries");
    if (tqEl) tqEl.textContent = "-";
  }
}

document.addEventListener("DOMContentLoaded", function () {
  renderExamples();
  loadHealth();
  loadQueryCount();

  const sfEl = S("search-form");
  if (sfEl) {
    sfEl.addEventListener("submit", function (e) {
      e.preventDefault();
      setOptionsOpen(false);
      doSearch();
    });
  }

  if (S("opts-btn")) {
    S("opts-btn").addEventListener("click", function () {
      setOptionsOpen(this.getAttribute("aria-expanded") !== "true");
    });
  }

  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    if (S("opts-btn") && S("opts-btn").getAttribute("aria-expanded") === "true") {
      setOptionsOpen(false);
      const ob = S("opts-btn");
      if (ob) ob.focus();
    }
  });

  for (const btn of document.querySelectorAll(".mode")) {
    btn.addEventListener("click", function () {
      for (const other of document.querySelectorAll(".mode")) other.setAttribute("aria-pressed", "false");
      btn.setAttribute("aria-pressed", "true");
      mode = btn.getAttribute("data-mode");
      const rhEl = S("rerank-h");
      if (rhEl) rhEl.textContent = MODE_LABELS[mode];
      updateOptionsSummary();
      searchFromFilters();
    });
  }

  const kEl = S("k");
  if (kEl) { kEl.addEventListener("input", function () { const kvEl = S("k-val"); if (kvEl) kvEl.textContent = this.value; updateOptionsSummary(); scheduleFilterSearch(); }); }
  const nEl = S("n");
  if (nEl) { nEl.addEventListener("input", function () { const nvEl = S("n-val"); if (nvEl) nvEl.textContent = this.value; updateOptionsSummary(); scheduleFilterSearch(); }); }
  const aEl = S("a");
  if (aEl) { aEl.addEventListener("input", function () { const avEl = S("a-val"); if (avEl) avEl.textContent = this.value; scheduleFilterSearch(); }); }
  const stemEl = S("stem");
  if (stemEl) stemEl.addEventListener("change", scheduleFilterSearch);

  const dcEl = S("doc-close");
  if (dcEl) dcEl.addEventListener("click", () => S("doc-dialog") ? S("doc-dialog").close() : null);
  const ddEl = S("doc-dialog");
  if (ddEl) ddEl.addEventListener("click", (e) => { if (e.target === ddEl) ddEl.close(); });

  restoreFromUrl();
  updateOptionsSummary();
});

// Kueri bisa dibagikan lewat URL: ?q=...&mode=...&k=...&n=...&alpha=...&stem=1
function restoreFromUrl() {
  const p = new URLSearchParams(window.location.search);
  const q = p.get("q");
  if (!q) return;

  if (MODE_LABELS[p.get("mode")]) {
    mode = p.get("mode");
    for (const btn of document.querySelectorAll(".mode")) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-mode") === mode ? "true" : "false");
    }
    const rhEl = S("rerank-h");
    if (rhEl) rhEl.textContent = MODE_LABELS[mode];
  }
  if (p.get("k")) { const kEl = S("k"); if (kEl) { kEl.value = p.get("k"); if (S("k-val")) S("k-val").textContent = kEl.value; } }
  if (p.get("n")) { const nEl = S("n"); if (nEl) { nEl.value = p.get("n"); if (S("n-val")) S("n-val").textContent = nEl.value; } }
  if (p.get("alpha")) { const aEl = S("a"); if (aEl) { aEl.value = p.get("alpha"); if (S("a-val")) S("a-val").textContent = aEl.value; } }
  if (p.get("stem") === "1") { const stemEl = S("stem"); if (stemEl) stemEl.checked = true; }

  doSearch(q);
}

function syncUrl(q) {
  const p = new URLSearchParams();
  p.set("q", q);
  p.set("mode", mode);
  const kEl = S("k");
  if (kEl) p.set("k", kEl.value);
  const nEl = S("n");
  if (nEl) p.set("n", nEl.value);
  const aEl = S("a");
  if (aEl) p.set("alpha", aEl.value);
  const stemEl = S("stem");
  if (stemEl) if (stemEl.checked) p.set("stem", "1");
  history.replaceState(null, "", "?" + p.toString());
}