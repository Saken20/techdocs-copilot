// PDF.js viewer + citation highlight + voice recording; chat itself is plain HTMX.
import * as pdfjs from "/static/vendor/pdfjs/pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.min.mjs";
const docs = new Map();
const canvas = document.getElementById("page");
const hl = document.getElementById("hl");
const title = document.getElementById("doc-title");

window.scrollChat = () => { const c = document.getElementById("chat"); c.scrollTop = c.scrollHeight; };
window.addUserMsg = (form) => {
  const q = form.querySelector("input[name=question]").value;
  const d = document.createElement("div");
  d.className = "msg user"; d.textContent = q;
  document.getElementById("chat").appendChild(d); window.scrollChat();
};

async function showCitation(docId, pageNo, bbox) {
  if (!docs.has(docId)) docs.set(docId, pdfjs.getDocument(`/api/docs/${encodeURIComponent(docId)}/pdf`).promise);
  const pdf = await docs.get(docId);
  const page = await pdf.getPage(pageNo);
  const wrap = document.getElementById("page-wrap");
  const scale = Math.min(1.6, Math.max(0.8, (wrap.parentElement.clientWidth - 40) / page.view[2]));
  const vp = page.getViewport({ scale });
  canvas.width = vp.width; canvas.height = vp.height;
  await page.render({ canvasContext: canvas.getContext("2d"), viewport: vp }).promise;
  // bbox is PyMuPDF top-left points; PDF space is bottom-left
  const h = page.view[3];
  const [x0, y0, x1, y1] = bbox;
  const r = vp.convertToViewportRectangle([x0, h - y1, x1, h - y0]);
  const left = Math.min(r[0], r[2]), top = Math.min(r[1], r[3]);
  Object.assign(hl.style, { left: `${left - 3}px`, top: `${top - 3}px`,
    width: `${Math.abs(r[2] - r[0]) + 6}px`, height: `${Math.abs(r[3] - r[1]) + 6}px` });
  hl.hidden = false;
  title.textContent = `${docId} · стр. ${pageNo}`;
  hl.scrollIntoView({ block: "center", behavior: "smooth" });
}

document.addEventListener("click", (e) => {
  const a = e.target.closest(".cite");
  if (!a) return;
  e.preventDefault();
  showCitation(a.dataset.doc, Number(a.dataset.page), a.dataset.bbox.split(",").map(Number))
    .catch((err) => { title.textContent = `Ошибка: ${err}`; });
});

// voice: MediaRecorder -> /api/voice -> transcript + answer + spoken reply
const mic = document.getElementById("mic");
let rec = null;
mic.addEventListener("click", async () => {
  if (rec) { rec.stop(); return; }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const chunks = [];
  rec = new MediaRecorder(stream);
  rec.ondataavailable = (ev) => chunks.push(ev.data);
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    mic.classList.remove("rec"); rec = null;
    const fd = new FormData();
    fd.append("audio", new Blob(chunks, { type: "audio/webm" }), "q.webm");
    const res = await fetch("/api/voice", { method: "POST", body: fd });
    const chat = document.getElementById("chat");
    if (!res.ok) { chat.insertAdjacentHTML("beforeend", `<div class="msg bot notfound">voice error ${res.status}</div>`); return; }
    const j = await res.json();
    const u = document.createElement("div"); u.className = "msg user"; u.textContent = `🎤 ${j.transcript}`;
    const b = document.createElement("div"); b.className = "msg bot";
    b.textContent = `${j.answer.text}\n(ASR ${j.timings_ms.asr} мс · RAG ${j.timings_ms.rag} мс · TTS ${j.timings_ms.tts} мс)`;
    const cites = document.createElement("div"); cites.className = "cites";
    j.answer.citations.forEach((c, i) => {
      const a = document.createElement("a"); a.href = "#"; a.className = "cite";
      a.dataset.doc = c.doc_id; a.dataset.page = c.page; a.dataset.bbox = c.bbox.join(",");
      a.textContent = `[${i + 1}] ${c.doc_id}, стр. ${c.page}`; cites.appendChild(a);
    });
    b.appendChild(cites); chat.append(u, b); window.scrollChat();
    new Audio(`data:audio/wav;base64,${j.audio_wav_b64}`).play();
  };
  rec.start(); mic.classList.add("rec");
});
