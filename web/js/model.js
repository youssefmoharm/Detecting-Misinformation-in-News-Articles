// Browser port of src/misinfo/classical.py + src/misinfo/features.py.
// Keep the two in sync: tests/test_web_parity.py runs this file under Node
// and compares its scores with the Python reference.

const WORD_RE = /[A-Za-z0-9_]+/g;
const SENTENCE_SPLIT_RE = /[.!?]+/;

export const STYLE_LABELS = {
  sensationalism_score: "Loaded words",
  exclamation_ratio: "Exclamation marks",
  question_ratio: "Question marks",
  caps_ratio: "ALL-CAPS words",
  avg_word_length: "Word length",
  type_token_ratio: "Vocabulary variety",
  avg_sentence_length: "Sentence length",
  text_length: "Article length",
};

function isCapsWord(w) {
  return /[A-Z]/.test(w) && !/[a-z]/.test(w);
}

function countChar(text, ch) {
  let n = 0;
  for (const c of text) if (c === ch) n++;
  return n;
}

export function styleFeatures(text, sensational) {
  text = text == null ? "" : String(text);
  const words = text.match(WORD_RE) || [];
  const nWords = words.length || 1;
  // Python's len() counts code points; String.length counts UTF-16 units.
  const nChars = Array.from(text).length || 1;
  const nSentences = text.split(SENTENCE_SPLIT_RE).length || 1;
  let sens = 0, caps = 0, totalLen = 0;
  for (const w of words) {
    if (sensational.has(w.toLowerCase())) sens++;
    if (isCapsWord(w)) caps++;
    totalLen += w.length;
  }
  return {
    sensationalism_score: sens / nWords,
    exclamation_ratio: countChar(text, "!") / nChars,
    question_ratio: countChar(text, "?") / nChars,
    caps_ratio: caps / nWords,
    avg_word_length: words.length ? totalLen / words.length : 0,
    type_token_ratio: new Set(words).size / nWords,
    avg_sentence_length: words.length / nSentences,
    text_length: Math.log(nChars + 1),
  };
}

export class LinearModel {
  constructor(json) {
    if (json.format !== "misinfo-linear-v1") throw new Error("Unknown model format: " + json.format);
    this.json = json;
    this.vocab = new Map(Object.entries(json.vocab));
    this.tokenRe = new RegExp(json.token_pattern, "g");
    this.sensational = new Set(json.style.sensational_words);
    this.meta = json.meta || {};
  }

  tokens(text) {
    return String(text).toLowerCase().match(this.tokenRe) || [];
  }

  analyze(text, topK = 8) {
    const toks = this.tokens(text);
    const counts = new Map();
    const bump = (g) => { if (this.vocab.has(g)) counts.set(g, (counts.get(g) || 0) + 1); };
    for (const t of toks) bump(t);
    for (let i = 0; i + 1 < toks.length; i++) bump(toks[i] + " " + toks[i + 1]);

    const weights = new Map();
    let sq = 0;
    for (const [g, c] of counts) {
      const w = (1 + Math.log(c)) * this.vocab.get(g)[0];
      weights.set(g, w);
      sq += w * w;
    }
    const norm = Math.sqrt(sq) || 1;

    let z = this.json.intercept;
    const terms = [];
    for (const [g, w] of weights) {
      const contribution = (w / norm) * this.vocab.get(g)[1];
      z += contribution;
      terms.push({ term: g, contribution });
    }

    const st = this.json.style;
    const raw = styleFeatures(text, this.sensational);
    const style = st.names.map((name, i) => {
      const contribution = ((raw[name] - st.mean[i]) / st.scale[i]) * st.coef[i];
      z += contribution;
      return { name, label: STYLE_LABELS[name] || name, value: raw[name], contribution };
    });

    terms.sort((a, b) => b.contribution - a.contribution);
    const pFake = 1 / (1 + Math.exp(-z));
    return {
      p_fake: pFake,
      label: pFake >= 0.5 ? "fake" : "real",
      toward_fake: terms.filter((t) => t.contribution > 0).slice(0, topK),
      toward_real: terms.filter((t) => t.contribution < 0).slice(-topK).reverse(),
      all_terms: terms,
      style,
      n_tokens: toks.length,
      n_known: counts.size,
      model: "tfidf-logreg",
    };
  }
}
