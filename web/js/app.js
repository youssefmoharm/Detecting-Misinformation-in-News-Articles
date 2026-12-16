import { LinearModel, STYLE_LABELS } from "./model.js";

const $ = (id) => document.getElementById(id);
const els = {
  form: $("form"), headline: $("headline"), body: $("article-body"), run: $("run"), clear: $("clear"),
  counts: $("counts"), samples: $("samples"), engine: $("engine"), idle: $("idle"), result: $("result"),
  stamp: $("stamp"), stampText: $("stamp-text"), pct: $("pct"), caption: $("score-caption"),
  needle: $("needle"), meter: $("meter"), fake: $("toward-fake"), real: $("toward-real"), style: $("style"),
  proof: $("proof"), proofText: $("proof-text"), ticker: $("ticker"), sheet: document.querySelector(".sheet"),
  desk: document.querySelector(".desk"),
};

const API = (window.SECOND_READ && window.SECOND_READ.api) ?? null;
const UNSURE = [0.35, 0.65];
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let model = null;

$("today").textContent = new Date().toLocaleDateString("en-GB", {
  weekday: "long", day: "numeric", month: "long", year: "numeric",
});

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function combine(title, text) {
  title = title.trim(); text = text.trim();
  return title ? `${title}\n\n${text}` : text;
}

function updateCounts() {
  const n = (els.body.value.match(/\S+/g) || []).length;
  els.counts.textContent = `${n.toLocaleString()} word${n === 1 ? "" : "s"}`;
}

// ---------- boot ----------
async function boot() {
  try {
    const [m, ex] = await Promise.all([
      fetch("model/model.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch("model/examples.json").then((r) => (r.ok ? r.json() : [])).catch(() => []),
    ]);
    model = new LinearModel(m);
    const meta = model.meta;
    els.engine.textContent = API ? "RoBERTa hybrid (server)" : "linear model, in-browser";
    if (meta.test_accuracy) {
      $("strip-test").textContent = `${(meta.test_accuracy * 100).toFixed(1)}% accurate on ${meta.n_test.toLocaleString()} held-out articles`;
      $("model-card").textContent =
        `In-browser model: ${Object.keys(m.vocab).length.toLocaleString()} phrases + 8 style features. ` +
        `Test accuracy ${(meta.test_accuracy * 100).toFixed(1)}%, macro F1 ${meta.test_f1_macro.toFixed(3)} on ${meta.n_test.toLocaleString()} articles it never saw in training.`;
    }
    if (meta.style_only_accuracy) $("style-acc").textContent = `${Math.round(meta.style_only_accuracy * 100)}%`;
    renderSamples(ex);
    renderTicker(ex);
  } catch (err) {
    els.engine.textContent = "model failed to load";
    console.error(err);
  }
}

function renderSamples(examples) {
  const names = { real: "Wire report", fake: "Viral post" };
  const seen = { real: 0, fake: 0 };
  examples.forEach((ex) => {
    seen[ex.label]++;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    const tag = ex.p_fake > 0.3 && ex.p_fake < 0.7 ? "Borderline" : `${names[ex.label]} ${seen[ex.label]}`;
    b.innerHTML = `<span class="mono">${escapeHtml(tag.toUpperCase())}</span>${escapeHtml(ex.title.slice(0, 58))}${ex.title.length > 58 ? "&hellip;" : ""}`;
    b.title = `Labelled ${ex.label} in the dataset`;
    b.addEventListener("click", () => {
      els.headline.value = ex.title;
      els.body.value = ex.text;
      updateCounts();
      analyze();
    });
    els.samples.appendChild(b);
  });
}

function renderTicker(examples) {
  if (!examples.length) return;
  const items = examples.map((ex) =>
    `<span class="tick-item"><span class="tick-tag ${ex.label}">${ex.label.toUpperCase()}</span>${escapeHtml(ex.title)}</span>`
  ).join("");
  els.ticker.innerHTML = items + items; // doubled for a seamless loop
}

// ---------- analysis ----------
async function score(title, text) {
  const content = combine(title, text);
  if (API !== null) {
    try {
      const r = await fetch(`${API}/api/analyze`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, text }),
      });
      if (r.ok) return { ...(await r.json()), content };
      throw new Error(`API ${r.status}`);
    } catch (err) {
      console.warn("API failed, using in-browser model", err);
      els.engine.textContent = "server busy, using in-browser model";
    }
  }
  return { ...model.analyze(content), content };
}

async function analyze() {
  const text = els.body.value.trim();
  if (!model || !text) { els.body.focus(); return; }
  els.run.disabled = true;
  els.sheet.classList.remove("reading"); void els.sheet.offsetWidth; els.sheet.classList.add("reading");
  const wait = reduceMotion ? 0 : 650;
  const [res] = await Promise.all([score(els.headline.value, text), new Promise((r) => setTimeout(r, wait))]);
  els.run.disabled = false;
  render(res);
}

function verdictFor(p) {
  if (p >= UNSURE[1]) return { cls: "fake", text: "Likely fake" };
  if (p <= UNSURE[0]) return { cls: "real", text: "Likely real" };
  return { cls: "unsure", text: "Can't tell" };
}

function countUp(el, to, ms = 900) {
  if (reduceMotion) { el.textContent = to; return; }
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / ms);
    el.textContent = Math.round(to * (1 - Math.pow(1 - k, 4)));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function termList(ol, terms, maxAbs) {
  ol.innerHTML = "";
  if (!terms.length) {
    ol.innerHTML = `<li class="empty" style="--i:0">Nothing notable</li>`;
    return;
  }
  terms.forEach((t, i) => {
    const li = document.createElement("li");
    li.style.setProperty("--i", i);
    li.innerHTML = `<span class="t">${escapeHtml(t.term)}</span><span class="bar" style="--w:${Math.max(0.06, Math.abs(t.contribution) / maxAbs).toFixed(3)}"></span>`;
    li.title = `${t.contribution > 0 ? "+" : ""}${t.contribution.toFixed(3)} to the log-odds of fake`;
    ol.appendChild(li);
  });
}

function fmtStyle(name, v) {
  switch (name) {
    case "text_length": return `${Math.round(Math.exp(v) - 1).toLocaleString()} ch`;
    case "avg_word_length": return `${v.toFixed(1)} ch`;
    case "avg_sentence_length": return `${v.toFixed(0)} w`;
    case "type_token_ratio": return `${(v * 100).toFixed(0)}%`;
    case "exclamation_ratio": case "question_ratio": return `${(v * 1000).toFixed(1)}‰`;
    default: return `${(v * 100).toFixed(1)}%`;
  }
}

function render(res) {
  const p = res.p_fake;
  const v = verdictFor(p);
  els.idle.hidden = true;
  els.result.hidden = false;

  els.stamp.className = `stamp ${v.cls}`;
  els.stampText.textContent = v.text;
  void els.stamp.offsetWidth;
  els.stamp.classList.add("slam");
  els.desk.classList.remove("shake"); void els.desk.offsetWidth; els.desk.classList.add("shake");

  countUp(els.pct, Math.round(p * 100));
  els.caption.textContent = res.model && res.model !== "tfidf-logreg"
    ? `chance this reads like fake news (${res.model})`
    : "chance this reads like fake news";
  els.needle.style.left = "50%";
  requestAnimationFrame(() => requestAnimationFrame(() => { els.needle.style.left = `${Math.min(99.4, Math.max(0.6, p * 100)).toFixed(1)}%`; }));
  els.meter.setAttribute("aria-label", `${Math.round(p * 100)} percent toward fake`);

  const maxAbs = Math.max(1e-6, ...[...res.toward_fake, ...res.toward_real].map((t) => Math.abs(t.contribution)));
  termList(els.fake, res.toward_fake, maxAbs);
  termList(els.real, res.toward_real, maxAbs);

  els.style.innerHTML = "";
  const styleMax = Math.max(1e-6, ...res.style.map((s) => Math.abs(s.contribution)));
  res.style.forEach((s, i) => {
    const li = document.createElement("li");
    li.style.setProperty("--i", i);
    const w = (Math.abs(s.contribution) / styleMax) * 50;
    const dir = s.contribution >= 0 ? "fake" : "real";
    li.innerHTML = `<span>${escapeHtml(s.label || STYLE_LABELS[s.name] || s.name)}</span>
      <span class="diverge"><i class="${dir}" style="width:${w.toFixed(1)}%"></i></span>
      <span class="val">${fmtStyle(s.name, s.value)}</span>`;
    li.title = `${s.contribution >= 0 ? "Pushes toward fake" : "Pushes toward real"} (${s.contribution.toFixed(3)})`;
    els.style.appendChild(li);
  });

  renderProof(res);
  if (matchMedia("(max-width: 900px)").matches) {
    document.querySelector(".verdict").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }
}

function renderProof(res) {
  const unigram = new Map();
  const source = res.all_terms || [...res.toward_fake, ...res.toward_real];
  for (const t of source) if (!t.term.includes(" ")) unigram.set(t.term, t.contribution);
  // Only mark the strongest words, otherwise the page turns into confetti.
  const strongest = [...unigram.entries()].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 30);
  const keep = new Map(strongest);
  const maxAbs = Math.max(1e-6, ...strongest.map(([, c]) => Math.abs(c)));

  let order = 0;
  const markup = (s) => escapeHtml(s).replace(/[A-Za-z0-9]{2,}/g, (w) => {
    const c = keep.get(w.toLowerCase());
    if (c === undefined) return w;
    const a = (0.1 + 0.32 * Math.abs(c) / maxAbs).toFixed(2);
    return `<mark class="${c > 0 ? "fake" : "real"}" style="--a:${a};--i:${order++ % 40}" title="${c > 0 ? "+" : ""}${c.toFixed(3)}">${w}</mark>`;
  });

  const title = els.headline.value.trim();
  const paras = els.body.value.trim().split(/\n\s*\n|\n/).filter((x) => x.trim());
  els.proofText.innerHTML = (title ? `<h3>${markup(title)}</h3>` : "") + paras.map((x) => `<p>${markup(x)}</p>`).join("");
  els.proof.hidden = false;
}

// ---------- events ----------
els.form.addEventListener("submit", (e) => { e.preventDefault(); analyze(); });
els.body.addEventListener("input", updateCounts);
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); analyze(); }
});
els.clear.addEventListener("click", () => {
  els.headline.value = ""; els.body.value = ""; updateCounts();
  els.result.hidden = true; els.idle.hidden = false; els.proof.hidden = true;
  els.body.focus();
});

boot();
