// Penilai relevansi: pilih kueri, beri grade 0/1/2, simpan ke data/qrels.json.
const $ = (id) => document.getElementById(id);
let pool = [];
let current = null;
let judgments = {};

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function showCandState(kind, title, text, retry) {
  const box = '<div class="state' + (kind === "error" ? " error" : "") + '">' +
    "<h2>" + esc(title) + "</h2><p>" + esc(text) + "</p>" +
    (retry ? '<div class="actions"><button class="btn" type="button" id="retry">Coba lagi</button></div>' : "") +
    "</div>";
  $("cand").innerHTML = box;
  if (retry) $("retry").addEventListener("click", loadPool);
}

async function loadPool() {
  $("progress").textContent = "memuat...";
  $("save-btn").disabled = true;
  showCandState("loading", "Memuat kandidat", "Mengambil pool BM25 dan dense untuk setiap kueri.");
  try {
    const r = await fetch("/api/qrels/pool");
    const data = await r.json();
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Permintaan ditolak server");
    pool = data.queries || [];
    if (pool.length === 0) {
      $("progress").textContent = "0 kueri";
      showCandState("empty", "Belum ada kueri", "data/queries.jsonl kosong, jadi tidak ada kandidat untuk dinilai.");
      return;
    }
    renderList(data.judged_queries || 0);
    showCandState("empty", "Pilih kueri", "Klik salah satu kueri di kiri. Setiap kandidat lalu bisa dinilai 0, 1, atau 2.");

    const wanted = new URLSearchParams(window.location.search).get("q");
    if (wanted && pool.some((q) => q.id === wanted)) selectQuery(wanted);
  } catch (e) {
    $("progress").textContent = "gagal";
    showCandState("error", "Pool kandidat gagal dimuat", e.message, true);
  }
}

function renderList(judgedQueries) {
  const el = $("qlist");
  el.innerHTML = pool.map((q) => {
    const total = q.candidates.length;
    const done = q.candidates.filter((c) => c.rel >= 0).length;
    const active = current && q.id === current.id;
    return '<button class="qrow' + (done === total && total > 0 ? " done" : "") + '" type="button" ' +
      'data-id="' + esc(q.id) + '" aria-current="' + (active ? "true" : "false") + '">' +
      "<span>" + esc(q.query) + "</span>" +
      '<span class="qcount">' + done + "/" + total + "</span></button>";
  }).join("");

  for (const btn of el.querySelectorAll(".qrow")) {
    btn.addEventListener("click", () => selectQuery(btn.getAttribute("data-id")));
  }
  const counted = typeof judgedQueries === "number" ? judgedQueries : pool.filter((q) => q.candidates.some((c) => c.rel >= 0)).length;
  $("progress").textContent = counted + " / " + pool.length + " kueri dinilai";
}

function selectQuery(id) {
  const q = pool.find((x) => x.id === id);
  if (!q) return;
  current = q;
  judgments = {};
  for (const c of q.candidates) if (c.rel >= 0) judgments[String(c.id)] = c.rel;

  for (const btn of document.querySelectorAll(".qrow")) {
    btn.setAttribute("aria-current", btn.getAttribute("data-id") === id ? "true" : "false");
  }
  $("cand-h").textContent = q.id + " · " + q.query;
  $("save-btn").disabled = false;
  $("save-note").textContent = "";
  $("export-note").textContent = "";
  renderCandidates();
}

function renderCandidates() {
  if (!current) return;
  $("cand").innerHTML = current.candidates.map((c) => {
    const meta = ["ID " + c.id, c.source, c.topic ? "Topik: " + c.topic : null].filter(Boolean).join(" · ");
    const buttons = [0, 1, 2].map((v) => {
      const on = judgments[String(c.id)] === v;
      const label = v === 0 ? "0 · tidak relevan" : v === 1 ? "1 · sebagian" : "2 · sangat relevan";
      return '<button type="button" data-v="' + v + '" data-doc="' + c.id + '" aria-pressed="' + on + '"' +
        (on ? ' class="rel' + v + '"' : "") + ">" + label + "</button>";
    }).join("");
    return '<article class="cand" data-doc="' + c.id + '">' +
      "<h3>" + esc(c.title) + "</h3>" +
      '<p class="meta">' + esc(meta) + "</p>" +
      '<p class="text">' + esc(c.text) + "</p>" +
      '<div class="rel" role="group" aria-label="Relevansi dokumen ' + c.id + '">' + buttons + "</div>" +
      "</article>";
  }).join("");

  for (const btn of $("cand").querySelectorAll(".rel button")) {
    btn.addEventListener("click", () => {
      const docId = btn.getAttribute("data-doc");
      const v = parseInt(btn.getAttribute("data-v"), 10);
      if (judgments[docId] === v) delete judgments[docId];
      else judgments[docId] = v;
      syncGroup(docId);
    });
  }
}

function syncGroup(docId) {
  const group = $("cand").querySelector('.rel[aria-label="Relevansi dokumen ' + docId + '"]');
  if (!group) return;
  for (const btn of group.querySelectorAll("button")) {
    const v = parseInt(btn.getAttribute("data-v"), 10);
    const on = judgments[docId] === v;
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.className = on ? "rel" + v : "";
  }
}

$("save-btn").addEventListener("click", async () => {
  if (!current) return;
  const btn = $("save-btn");
  btn.disabled = true;
  $("export-note").textContent = "";
  try {
    const payload = {};
    for (const c of current.candidates) {
      const v = judgments[String(c.id)];
      payload[String(c.id)] = v === undefined ? -1 : v;
    }

    const r = await fetch("/api/qrels", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query_id: current.id, judgments: payload }),
    });
    const out = await r.json();
    if (!r.ok) throw new Error(typeof out.detail === "string" ? out.detail : "Permintaan ditolak server");

    for (const c of current.candidates) c.rel = judgments[String(c.id)] ?? -1;
    renderList(out.total_queries_judged);
    $("save-note").textContent = out.judged_docs > 0
      ? "Tersimpan: " + out.judged_docs + " dokumen untuk " + current.id + "."
      : "Penilaian " + current.id + " dikosongkan.";
  } catch (e) {
    $("save-note").textContent = "Gagal menyimpan: " + e.message;
  } finally {
    btn.disabled = false;
  }
});

$("export-btn").addEventListener("click", async () => {
  const note = $("export-note");
  try {
    const r = await fetch("/api/qrels/export");
    const d = await r.json();
    if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "Permintaan ditolak server");
    if (!d.rows) {
      note.textContent = "Belum ada penilaian untuk diekspor.";
      return;
    }
    const blob = new Blob([d.csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "qrels.csv";
    a.click();
    URL.revokeObjectURL(a.href);
    note.textContent = "qrels.csv diunduh: " + d.rows + " baris dari " + d.queries + " kueri.";
  } catch (e) {
    note.textContent = "Ekspor gagal: " + e.message;
  }
});

loadPool();
