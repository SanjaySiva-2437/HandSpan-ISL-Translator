// Turn a sequence of recognised ISL signs (gloss, in signing order) into a readable English sentence.
//
// ISL grammar differs from English: no "is/am/are", no articles, question words at the END,
// negation at the end, time words first, and roughly subject-object-verb order. These rules cover
// the patterns the vocabulary can express (greetings, pronouns, people, adjectives, nouns, time and
// question words). Anything the rules do not understand is kept in signing order, so nothing is lost.
// The gloss (signing order) is always shown next to the English, so the user can check it.
//
// Pure functions, no DOM: tested with node (scripts/test_sentence.mjs).

const PRONOUNS = {
  "i": { s: "I", o: "me", be: "am" },
  "you": { s: "you", o: "you", be: "are" },
  "you (plural)": { s: "you all", o: "you all", be: "are" },
  "he": { s: "he", o: "him", be: "is" },
  "she": { s: "she", o: "her", be: "is" },
  "it": { s: "it", o: "it", be: "is" },
  "we": { s: "we", o: "us", be: "are" },
  "they": { s: "they", o: "them", be: "are" },
};
const GREETINGS = {
  "hello": "Hello!", "how are you": "How are you?", "alright": "Alright.", "thank you": "Thank you.",
  "pleased": "Pleased to meet you.", "good morning": "Good morning!", "good afternoon": "Good afternoon!",
  "good evening": "Good evening!", "good night": "Good night!", "welcome": "Welcome!", "sorry": "Sorry.",
  "bye": "Bye!", "goodbye": "Goodbye!", "please": "Please.",
};
const WH = ["what", "where", "when", "who", "why", "how", "which", "how much", "how many", "whose"];
const NEG = ["not", "no", "never", "nothing"];
const TIME = ["today", "tomorrow", "yesterday", "now", "later", "morning", "evening", "night", "afternoon",
  "week", "month", "year", "day", "time", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
const PROPER = /^(monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|india|god)$/i;
// family words read naturally without an article ("Mother is happy")
const NO_ARTICLE = /^(mother|father|mom|dad|brother|sister|grandmother|grandfather|son|daughter|husband|wife|uncle|aunt|parents|family|friend)$/i;

export const key = (w) => w.trim().toLowerCase();

// Category of a word. meta.categories (from export_onnx.py --categories) wins; otherwise a guess.
export function kindOf(word, category = "") {
  const k = key(word), c = (category || "").toLowerCase();
  if (k in PRONOUNS) return "pronoun";
  if (k in GREETINGS) return "greeting";
  if (WH.includes(k)) return "wh";
  if (NEG.includes(k)) return "neg";
  if (c.startsWith("adjective")) return "adj";
  if (c.startsWith("people") || c.startsWith("jobs")) return "person";
  if (c.startsWith("days") || TIME.includes(k)) return "time";
  if (c.startsWith("greeting")) return "greeting";
  if (c.startsWith("pronoun")) return "pronoun";
  if (c.startsWith("colour") || c.startsWith("color")) return "adj";
  return "noun";
}

function plainWord(w) {
  const k = key(w);
  if (k === "i") return "I";
  let s = w.trim().replace(/\s*\((?!plural)[^)]*\)\s*/g, " ").trim();   // "Race (ethnicity)" -> "Race"
  return PROPER.test(s) ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s.toLowerCase();
}
const article = (w) => (NO_ARTICLE.test(w) ? "" : /^[aeiou]/i.test(w) ? "an " : "a ");
const theNoun = (w) => (NO_ARTICLE.test(w) || PROPER.test(w) ? w : "the " + w);
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const listJoin = (a) => (a.length <= 1 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);

// one clause without greetings
function clause(tokens) {
  let wh = null, neg = false;
  const time = [], rest = [];
  for (const t of tokens) {
    if (t.kind === "wh") wh = wh || plainWord(t.word);
    else if (t.kind === "neg") neg = true;
    else if (t.kind === "time") time.push(plainWord(t.word));
    else rest.push(t);
  }
  // subject = first pronoun, else first person-noun
  let si = rest.findIndex((t) => t.kind === "pronoun");
  if (si < 0) si = rest.findIndex((t) => t.kind === "person");
  const subj = si >= 0 ? rest[si] : null;
  const pred = rest.filter((_, i) => i !== si);
  const P = subj && subj.kind === "pronoun" ? PRONOUNS[key(subj.word)] : null;
  const subjText = P ? P.s : subj ? theNoun(plainWord(subj.word)) : "";
  const be = P ? P.be : "is";
  const not = neg ? " not" : "";
  const timeText = time.length ? cap(time.join(" ")) : "";
  const words = (arr) => arr.map((t) => (t.kind === "pronoun" ? PRONOUNS[key(t.word)].o : plainWord(t.word)));

  let s, q = !!wh;
  const adjs = pred.filter((t) => t.kind === "adj"), others = pred.filter((t) => t.kind !== "adj");

  if (wh) {
    // ISL: "you where" -> "Where are you?";  "school where" -> "Where is the school?"
    if (subj) s = `${wh} ${be}${not} ${subjText}${others.length ? " " + words(others).join(" ") : ""}${adjs.length ? " " + listJoin(words(adjs)) : ""}`;
    else if (pred.length) {
      const nouns = words(others), a = words(adjs);
      const obj = nouns.length ? theNoun(nouns.join(" ")) : "";
      s = `${wh} is${not} ${[obj, a.join(" ")].filter(Boolean).join(" ")}`;
    } else s = wh;
  } else if (subj && pred.length && others.length === 0) {
    // "I happy" -> "I am happy";  "mother happy" -> "Mother is happy"
    s = `${subjText} ${be}${not} ${listJoin(words(adjs))}`;
  } else if (subj && others.length === 1 && others[0].kind === "person" && adjs.length === 0) {
    // "I teacher" -> "I am a teacher"
    const n = plainWord(others[0].word);
    s = `${subjText} ${be}${not} ${article(n)}${n}`;
  } else if (!subj && others.length >= 1 && adjs.length >= 1 && pred.indexOf(adjs[0]) > pred.indexOf(others[0])) {
    // ISL puts the adjective after the noun: "house big" -> "The house is big"
    s = `${theNoun(words(others).join(" "))} is${not} ${listJoin(words(adjs))}`;
  } else {
    // not enough structure to rebuild: keep signing order, with the subject first
    const parts = [subjText, ...words(pred)].filter(Boolean);
    s = parts.join(" ") + (neg ? " (not)" : "");
  }
  if (timeText) s = `${timeText}, ${s}`;
  s = cap(s.replace(/\s+/g, " ").trim());
  return s ? s + (q ? "?" : ".") : "";
}

// tokens: [{ word: "I", category: "Pronouns" }, ...]  ->  English text
export function glossToEnglish(tokens) {
  const toks = [];
  for (const t of tokens) {                                 // drop accidental repeats of the same sign
    if (!toks.length || key(toks[toks.length - 1].word) !== key(t.word)) toks.push({ ...t, kind: kindOf(t.word, t.category) });
  }
  const out = [];
  let cur = [];
  const flush = () => { if (cur.length) { const c = clause(cur); if (c) out.push(c); cur = []; } };
  for (const t of toks) {
    if (t.kind === "greeting") { flush(); out.push(GREETINGS[key(t.word)] || cap(plainWord(t.word)) + "."); }
    else cur.push(t);
  }
  flush();
  return out.join(" ");
}
