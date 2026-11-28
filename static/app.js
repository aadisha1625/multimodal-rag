const $ = (selector) => document.querySelector(selector);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const ui = {
  drop: $("#drop"), file: $("#file"), job: $("#job"), jobStage: $("#job-stage"), jobCount: $("#job-count"),
  jobBar: $("#job-bar"), jobName: $("#job-name"), uploadError: $("#upload-error"),
  doc: $("#doc"), docKind: $("#doc-kind"), docName: $("#doc-name"), docMeta: $("#doc-meta"),
  galleryWrap: $("#gallery-wrap"), gallery: $("#gallery"),
  thread: $("#thread"), empty: $("#empty"), examples: $("#examples"),
  composer: $("#composer"), question: $("#question"), ask: $("#ask"), lightbox: $("#lightbox"),
};
const app = { document: null, jobStatus: null, jobPhase: null, galleryKey: "", asking: false, polling: false };

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch { /* non-JSON error page */ }
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail
      : Array.isArray(data.detail) ? data.detail[0]?.msg : null;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return data;
}

/* ---------- Document status & upload ---------- */

async function refreshStatus() {
  let data;
  try {
    data = await api("/api/status");
  } catch (error) {
    showUploadError("Can't reach the server. Is app.py still running?");
    setTimeout(refreshStatus, 3000);
    return;
  }
  const previous = app.jobPhase;
  app.jobStatus = data.job?.status || null;
  app.jobPhase = app.jobStatus === "running" ? data.job.phase : app.jobStatus;
  renderDocument(data.document);
  renderJob(data.job);
  const doc = data.document;
  if (previous === "reading" && app.jobPhase === "figures" && doc) {
    addNote(doc.chunks
      ? `${doc.name}: text and tables are ready — you can ask questions now. ` +
        `${doc.pending} figure${doc.pending === 1 ? " is" : "s are"} being analysed in the background.`
      : `${doc.name} is being analysed — this takes a few seconds.`);
  }
  if (previous && previous !== "done" && app.jobPhase === "done" && doc) {
    const c = doc.counts;
    addNote(`${doc.name} is fully ready — ${c.text} text passages, ${c.table} table rows, ${c.image} figures.`);
  }
  updateControls();
  if (app.jobStatus === "running") {
    app.polling = true;
    setTimeout(refreshStatus, 1000);
  } else {
    app.polling = false;
  }
}

function renderJob(job) {
  const running = job?.status === "running";
  ui.job.hidden = !running;
  if (job?.status === "error") showUploadError(`Couldn't process ${job.name}: ${job.error}`);
  else if (job?.warning) showUploadError(job.warning);
  if (!running) return;
  ui.uploadError.hidden = true;
  ui.jobStage.textContent = job.stage || "Working";
  ui.jobCount.textContent = job.total ? `${job.done} / ${job.total}` : "";
  ui.jobName.textContent = job.phase === "figures" && app.document?.chunks
    ? "You can ask questions while figures are analysed" : job.name;
  const bar = ui.jobBar.parentElement;
  bar.classList.toggle("indeterminate", !job.total);
  ui.jobBar.style.width = job.total ? `${Math.round((job.done / job.total) * 100)}%` : "";
}

function renderDocument(doc) {
  app.document = doc;
  ui.doc.hidden = !doc;
  if (!doc) return;
  ui.docKind.textContent = doc.kind === "pdf" ? "PDF" : "IMG";
  ui.docName.textContent = doc.name;
  ui.docMeta.textContent = doc.kind === "pdf"
    ? `${doc.pages} page${doc.pages === 1 ? "" : "s"} with content · processed ${doc.processed_at}`
    : `Image · processed ${doc.processed_at}`;
  $("#stat-text").textContent = doc.counts.text;
  $("#stat-table").textContent = doc.counts.table;
  $("#stat-image").textContent = doc.counts.image;
  // Rebuild thumbnails only when something changed, so polling doesn't reload images.
  const key = JSON.stringify(doc.figures);
  if (key !== app.galleryKey) {
    app.galleryKey = key;
    const labels = { pending: "Analysing…", failed: "Not analysed" };
    ui.gallery.replaceChildren(...doc.figures.map((f) => {
      const thumb = thumbnail(f.url, labels[f.status] || `Page ${f.page}`, f.caption || `Figure on page ${f.page}`);
      if (labels[f.status]) thumb.classList.add(f.status);
      return thumb;
    }));
  }
  ui.galleryWrap.hidden = !doc.figures.length;
}

function showUploadError(message) {
  ui.uploadError.textContent = message;
  ui.uploadError.hidden = false;
}

async function upload(file) {
  if (!file || app.jobStatus === "running") return;
  ui.uploadError.hidden = true;
  const form = new FormData();
  form.append("file", file);
  try {
    await api("/api/documents", { method: "POST", body: form });
  } catch (error) {
    showUploadError(error.message);
    return;
  }
  if (!app.polling) refreshStatus();
}

ui.file.addEventListener("change", () => { upload(ui.file.files[0]); ui.file.value = ""; });
ui.drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); ui.file.click(); } });
["dragenter", "dragover"].forEach((type) => ui.drop.addEventListener(type, (e) => { e.preventDefault(); ui.drop.classList.add("over"); }));
["dragleave", "drop"].forEach((type) => ui.drop.addEventListener(type, () => ui.drop.classList.remove("over")));
ui.drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); });
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => e.preventDefault());

/* ---------- Conversation ---------- */

function updateControls() {
  const running = app.jobStatus === "running";
  // Questions are allowed while figures are analysed, as long as something is indexed.
  const processing = running && (app.jobPhase === "reading" || !app.document?.chunks);
  const ready = Boolean(app.document) && !processing;
  ui.drop.classList.toggle("disabled", running);
  ui.question.disabled = !ready;
  ui.ask.disabled = !ready || app.asking;
  ui.examples.querySelectorAll("button").forEach((b) => { b.disabled = !ready || app.asking; });
  ui.question.placeholder = processing ? "Processing the document…"
    : ready ? "Ask about the document…" : "Upload a document to start asking questions";
}

function append(node) {
  ui.empty.hidden = true;
  ui.thread.append(node);
  node.scrollIntoView({ behavior: "smooth", block: "end" });
  return node;
}

function addNote(text) { append(el("div", "msg note", text)); }

function thumbnail(url, label, caption) {
  const button = el("button", "thumb");
  button.type = "button";
  const img = el("img");
  img.src = url;
  img.alt = caption;
  img.loading = "lazy";
  button.append(img);
  if (label) button.append(el("span", "", label));
  button.addEventListener("click", () => openLightbox(url, caption));
  return button;
}

function openLightbox(url, caption) {
  ui.lightbox.querySelector("img").src = url;
  ui.lightbox.querySelector("img").alt = caption;
  ui.lightbox.querySelector(".caption").textContent = caption;
  ui.lightbox.showModal();
}
ui.lightbox.querySelector(".close").addEventListener("click", () => ui.lightbox.close());
ui.lightbox.addEventListener("click", (e) => { if (e.target === ui.lightbox) ui.lightbox.close(); });

const TYPE_LABELS = { text: "Text", table: "Table row", image: "Figure" };

function renderSources(sources) {
  const details = el("details", "sources");
  const pages = [...new Set(sources.map((s) => Number(s.page)))].sort((a, b) => a - b);
  const figures = sources.filter((s) => s.type === "image").length;
  details.append(el("summary", "", `${sources.length} sources · pages ${pages.join(", ")}` +
    (figures ? ` · ${figures} figure${figures > 1 ? "s" : ""}` : "")));
  const list = el("div", "source-list");
  for (const source of sources) {
    const item = el("div", "source");
    item.dataset.page = source.page;
    const head = el("div", "source-head");
    head.append(el("span", "badge", `Source ${source.n}`), el("span", "badge page", `Page ${source.page}`),
      el("span", "badge", TYPE_LABELS[source.type] || source.type), el("span", "score", `rank score ${source.score}`));
    const body = el("div", "source-body");
    if (source.image_url) body.append(thumbnail(source.image_url, "", `Figure on page ${source.page}`));
    const column = el("div");
    column.style.flex = "1";
    column.style.minWidth = "0";
    const text = el("div", "source-text", source.text);
    column.append(text);
    if (source.text.length > 420) {
      const more = el("button", "more", "Show full passage");
      more.type = "button";
      more.addEventListener("click", () => {
        const open = text.classList.toggle("open");
        more.textContent = open ? "Show less" : "Show full passage";
      });
      column.append(more);
    }
    body.append(column);
    item.append(head, body);
    list.append(item);
  }
  details.append(list);
  return details;
}

function pendingMessage() {
  const node = el("div", "msg bot");
  const typing = el("div", "typing");
  const dots = el("span", "dots");
  dots.append(el("i"), el("i"), el("i"));
  typing.append(dots, el("span", "", "Searching the document and writing an answer…"));
  node.append(typing);
  return node;
}

async function ask(question) {
  question = question.trim();
  if (!question || app.asking || !app.document) return;
  app.asking = true;
  updateControls();
  const userMessage = el("div", "msg user");
  userMessage.append(el("p", "", question));
  append(userMessage);
  const reply = append(pendingMessage());
  try {
    const data = await api("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    const answer = el("div", "answer");
    answer.innerHTML = window.renderMarkdown(data.answer);  // renderer escapes all HTML
    const sources = renderSources(data.sources);
    answer.addEventListener("click", (e) => {
      const cite = e.target.closest(".cite");
      if (!cite) return;
      sources.open = true;
      const match = sources.querySelector(`.source[data-page="${cite.dataset.page}"]`);
      if (match) {
        match.scrollIntoView({ behavior: "smooth", block: "center" });
        match.classList.add("flash");
        setTimeout(() => match.classList.remove("flash"), 1400);
      }
    });
    reply.replaceChildren(answer, sources);
  } catch (error) {
    reply.classList.add("failed");
    const retry = el("button", "retry", "Try again");
    retry.type = "button";
    retry.addEventListener("click", () => { reply.remove(); userMessage.remove(); ask(question); });
    reply.replaceChildren(el("div", "answer", error.message), retry);
  } finally {
    app.asking = false;
    updateControls();
    ui.question.focus();
  }
}

function resizeComposer() {
  ui.question.style.height = "auto";
  ui.question.style.height = `${ui.question.scrollHeight}px`;
}

ui.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = ui.question.value;
  if (!question.trim() || app.asking) return;
  ui.question.value = "";
  resizeComposer();
  ask(question);
});
ui.question.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ui.composer.requestSubmit(); }
});
ui.question.addEventListener("input", resizeComposer);
ui.examples.addEventListener("click", (e) => { if (e.target.matches("button")) ask(e.target.textContent); });

refreshStatus();
