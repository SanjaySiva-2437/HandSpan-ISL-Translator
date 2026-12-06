// ISL Translator: camera -> MediaPipe landmarks -> 32-frame clip -> ONNX model -> word / sentence + speech.
// The landmark vector MUST follow docs/spec.md exactly (same as scripts/extract_landmarks.py).
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { glossToEnglish } from "./sentence.js";

const CFG = window.ISL_CFG;
const T = 32, NF = 142;
const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];   // nose, shoulders, elbows, wrists
const ASPECT_TRAIN = 1920 / 1080;               // training videos are 16:9
const MIN_LIKELY = 0.4, MARGIN = 2;             // or accept 40%+ when it is at least 2x the runner-up
const START_FRAMES = 3, PAD = 8, PRE = 20, MAX_SECONDS = 6, MIN_HAND_FRAMES = 8;
const STOP_WORD = 1.0;      // word mode: hands down this long ends the sign
const STOP_SENT = 0.5;      // sentence mode: a shorter pause ends each word
const SENT_END = 2.0;       // sentence mode: hands down this long after the last word finishes the sentence
// "hold still" word boundaries. Speeds in shoulder-widths per second, times in seconds (independent of the camera frame rate)
const STILL = 0.6, MOVE = 1.2, HOLD_S = 0.3, MIN_SIGN_S = 0.5, MIN_MOVED_S = 0.2;
const ACTIVE_Y = 1.2;       // a hand counts as "signing" when its wrist is above this line (shoulder-widths below the shoulders)

const $ = (id) => document.getElementById(id);
const store = { get(k, d) { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
                set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} } };
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const chip = $("chip"), btnCam = $("btnCam"), btnRec = $("btnRec"), btnListen = $("btnListen");

let hand, pose, session, labels = [], categories = [];
let running = false, state = "idle";       // idle | recording
let buf = [], pre = [], handRun = 0, lastHandT = 0, startT = 0, manual = false;
let lastVideoTime = -1, tsCounter = 0;
let hukumArmed = false, hukumRun = false;   // the MVP button: only this path can play the animation
let fileMode = false, lastClip = null, lastInfo = "";
let mode = store.get("isl.mode", "sent");   // "sent" | "word"
let prevF = null, prevT = 0, stillFor = 0, moved = 0, needMotion = false;
let tokens = [], lastWordT = 0, sentences = [];

function setChip(text, kind = "") { chip.textContent = text; chip.className = "chip " + kind; }
const threshold = () => +$("thresh").value / 100;
const pauseStyle = () => document.querySelector('input[name="pauseStyle"]:checked').value;

// ---- categories for the sentence builder (meta.json from export_onnx.py --categories, else a guess) ----
const FALLBACK_CAT = { i: "Pronouns", you: "Pronouns", he: "Pronouns", she: "Pronouns", it: "Pronouns", we: "Pronouns",
  "you (plural)": "Pronouns", they: "Pronouns", hello: "Greetings", "how are you": "Greetings", alright: "Greetings",
  "good morning": "Greetings", "good afternoon": "Greetings", "good evening": "Greetings", "good night": "Greetings",
  "thank you": "Greetings", pleased: "Greetings" };

async function init() {
  setChip("Loading models…");
  const fileset = await FilesetResolver.forVisionTasks(CFG.wasm);
  const common = { runningMode: "VIDEO" };
  hand = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: CFG.hand }, numHands: 2,
    minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3, ...common });
  pose = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: CFG.pose }, numPoses: 1, ...common });
  session = await ort.InferenceSession.create("model/sign_model.onnx");
  labels = await (await fetch("model/labels.json")).json();
  try {
    const r = await fetch("model/meta.json");
    if (r.ok) { const m = await r.json(); if (m.categories && m.categories.length === labels.length) categories = m.categories; }
  } catch (e) {}
  if (!categories.length) categories = labels.map((l) => FALLBACK_CAT[l.toLowerCase()] || "");
  $("modelInfo").textContent = `Indian Sign Language to English · ${labels.filter((l) => !/hukum/i.test(l)).length} signs`;
  $("collectWord").innerHTML = [...labels].sort((x, y) => x.localeCompare(y)).map((l) => `<option>${l}</option>`).join("");
  setChip("Ready");
  btnCam.disabled = false; $("btnFile").disabled = false;
  await startCamera();                      // start listening right away
}

// ---- landmark vector (spec v1) ----
function frameFeatures(hr, pr, aspect) {
  if (!pr.landmarks || !pr.landmarks.length) return null;
  const k = aspect / ASPECT_TRAIN;               // express x as if the frame had the training aspect
  const pl = pr.landmarks[0];
  const pxy = POSE_IDX.map((i) => [pl[i].x * k, pl[i].y]);
  const cx = (pxy[1][0] + pxy[2][0]) / 2, cy = (pxy[1][1] + pxy[2][1]) / 2;
  const scale = Math.hypot(pxy[1][0] - pxy[2][0], pxy[1][1] - pxy[2][1]);
  if (scale < 1e-4) return null;
  const f = new Float32Array(NF);
  pxy.forEach((p, i) => { f[126 + 2 * i] = (p[0] - cx) / scale; f[127 + 2 * i] = (p[1] - cy) / scale; });

  const handed = hr.handedness || hr.handednesses || [];
  let hands = (hr.landmarks || []).map((lm, i) => ({
    label: handed[i][0].categoryName,
    pts: lm.map((p) => [p.x * k, p.y, p.z]) }));
  if (hands.length === 2 && hands[0].label === hands[1].label) {
    hands.sort((a, b) => a.pts[0][0] - b.pts[0][0]);
    hands[0].label = "Left"; hands[1].label = "Right";
  }
  const slots = {};
  hands.forEach((h) => { slots[h.label === "Left" ? 0 : 1] = h.pts; });
  for (const s of [0, 1]) {
    if (!slots[s]) continue;
    slots[s].forEach((p, j) => {
      const o = s * 63 + j * 3;
      f[o] = (p[0] - cx) / scale; f[o + 1] = (p[1] - cy) / scale; f[o + 2] = p[2] / scale;
    });
    f[140 + s] = 1;
  }
  return f;
}
const hasHand = (f) => f[140] > 0 || f[141] > 0;
// signing = a hand is up (wrist above the waist line). The pose wrists count too, so a sign is caught
// from the moment the arm starts to rise even if the hand detector loses the hand for a moment.
const wristUp = (f) => f[137] < ACTIVE_Y || f[139] < ACTIVE_Y;
const isActive = (f) => (f[140] > 0 && f[1] < ACTIVE_Y) || (f[141] > 0 && f[64] < ACTIVE_Y) || wristUp(f);
// how fast the hands move (shoulder widths per second): wrist and index tip of each visible hand
function motion(f, p, dt) {
  if (!p || !(dt > 0) || dt > 0.25) return null;
  let m = -1;
  for (const s of [0, 1]) {
    if (!(f[140 + s] > 0 && p[140 + s] > 0)) continue;
    for (const j of [0, 8]) { const o = s * 63 + j * 3; m = Math.max(m, Math.hypot(f[o] - p[o], f[o + 1] - p[o + 1])); }
  }
  return m < 0 ? null : m / dt;
}

// ---- framing check ----
function framing(pr) {
  if (!pr.landmarks || !pr.landmarks.length) return { ok: false, msg: "Step into view" };
  const pl = pr.landmarks[0], nose = pl[0], ls = pl[11], rs = pl[12];
  const vis = (p) => (p.visibility === undefined ? 1 : p.visibility) > 0.5;
  if (!vis(nose) || !vis(ls) || !vis(rs)) return { ok: false, msg: "Show your head and both shoulders" };
  const w = Math.abs(ls.x - rs.x);
  const inside = (p) => p.x > 0.03 && p.x < 0.97 && p.y > 0.03 && p.y < 0.92;
  if (!inside(nose) || !inside(ls) || !inside(rs)) return { ok: false, msg: "Move so your shoulders are fully in view" };
  if (w < 0.12) return { ok: false, msg: "Move a little closer" };
  if (w > 0.6) return { ok: false, msg: "Step back a little" };
  return { ok: true, msg: "" };
}

// ---- inference ----
function resample(frames) {
  const out = new Float32Array(T * NF), n = frames.length;
  for (let t = 0; t < T; t++) {
    const i = Math.round((t * (n - 1)) / (T - 1));    // = np.linspace(0, n-1, 32).round()
    out.set(frames[i], t * NF);
  }
  return out;
}
function softmax(a) {
  const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = e.reduce((x, y) => x + y, 0);
  return e.map((v) => v / s);
}
async function predict(frames, show = true) {
  const clip = resample(frames);
  lastClip = clip; $("btnSave").disabled = false;
  if (show && $("collectOn").checked && !fileMode) { addCollected(clip); return null; }
  const input = new ort.Tensor("float32", clip, [1, T, NF]);
  const logits = (await session.run({ clip: input })).logits.data;
  const p = softmax(Array.from(logits));
  const top = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  if (show) showResult(top);
  return top;
}
const isHukum = (i) => /hukum/i.test(labels[i]);

function speak(text) {
  if (!text || !$("speak").checked || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}
function caption(text, sub = "") {
  const c = $("caption");
  c.innerHTML = ""; c.append(text); if (sub) { const s = document.createElement("small"); s.textContent = sub; c.append(s); }
  c.classList.add("show"); clearTimeout(caption.t); caption.t = setTimeout(() => c.classList.remove("show"), 1800);
}

function showResult(top) {
  if (hukumRun) {                      // the MVP button was used for this clip
    hukumRun = false;
    const h = top.find(([p, i]) => isHukum(i) && p >= 0.1);
    if (h) { caption(labels[h[1]], `${(h[0] * 100).toFixed(0)}%`); hukumShow(); return; }
  }
  const [p1, i1] = top[0];
  const p2 = top[1] ? top[1][0] : 0;
  const strong = p1 >= threshold();
  const likely = !strong && p1 >= MIN_LIKELY && p1 >= MARGIN * p2;
  const sure = (strong || likely) && !isHukum(i1);   // Hukum never fires from live listening: use the MVP button
  caption(sure ? labels[i1] : "Not sure, sign again", `${(p1 * 100).toFixed(0)}%`);

  // word view (kept up to date in both modes, shown in word mode)
  $("word").textContent = sure ? labels[i1] : "Not sure";
  $("hint").textContent = (isHukum(i1) ? "Looks like Hukum. Use the MVP button to play it." : strong ? "Best match" : likely ? "Likely match" : "Low confidence. Try again, slower and fully in view.") + (lastInfo ? "  [" + lastInfo + "]" : "");
  $("bars").innerHTML = top.map(([p, i]) =>
    `<div class="barrow"><span class="name">${labels[i]}</span><span class="track"><span class="fill" style="width:${(p * 100).toFixed(0)}%"></span></span><span class="pct">${(p * 100).toFixed(0)}%</span></div>`).join("");
  if (!sure) return;
  if (mode === "word") {
    const h = document.createElement("span"); h.textContent = labels[i1]; $("history").appendChild(h);
    speak(labels[i1]);
  } else {
    addToken(i1, p1);
  }
}

// ---- sentence building ----
function addToken(i, p) {
  tokens.push({ word: labels[i], category: categories[i] || "", p });
  lastWordT = performance.now();
  renderSentence(true);
}
function renderSentence(fresh = false) {
  const g = $("gloss");
  g.innerHTML = "";
  tokens.forEach((t, k) => {
    const el = document.createElement("span");
    el.className = "tok" + (fresh && k === tokens.length - 1 ? " new" : "");
    el.textContent = t.word;
    const s = document.createElement("small"); s.textContent = `${Math.round(t.p * 100)}%`; el.append(s);
    g.append(el);
  });
  $("english").textContent = glossToEnglish(tokens);
  const has = tokens.length > 0;
  $("btnFinish").disabled = !has; $("btnUndoWord").disabled = !has;
  $("btnSpeakSent").disabled = !has && !sentences.length;
}
function finishSentence() {
  if (!tokens.length) return;
  const text = glossToEnglish(tokens), gloss = tokens.map((t) => t.word).join(" ");
  sentences.unshift({ text, gloss });
  speak(text);
  const li = document.createElement("li");
  const b = document.createElement("b"); b.textContent = text;
  li.append(b, document.createTextNode(`  (${gloss})`));
  $("sentHistory").prepend(li);
  tokens = [];
  renderSentence();
  $("english").textContent = text;          // keep the finished sentence on screen until the next sign
  setChip("Sentence finished", "live");
}
$("btnFinish").onclick = finishSentence;
$("btnUndoWord").onclick = () => { tokens.pop(); renderSentence(); };
$("btnSpeakSent").onclick = () => speak(tokens.length ? glossToEnglish(tokens) : sentences[0] && sentences[0].text);

// ---- easter egg: full-screen "Hukum!" animation (MVP button only) ----
// Optional: put hukum.mp4 / .webm (up to 60 s; the animation matches the clip) or hukum.jpg / .png / .webp in the app folder.
const hukumMedia = { video: null, image: null };
(async () => {
  for (const f of ["hukum.mp4", "hukum.webm"]) {
    try { if ((await fetch(f, { method: "HEAD" })).ok) { hukumMedia.video = f; const pv = document.createElement("video"); pv.preload = "metadata"; pv.onloadedmetadata = () => { if (isFinite(pv.duration)) hukumMedia.dur = pv.duration; }; pv.src = f; break; } } catch (e) {}
  }
  if (!hukumMedia.video) for (const f of ["hukum.jpg", "hukum.png", "hukum.webp"]) {
    try { if ((await fetch(f, { method: "HEAD" })).ok) { hukumMedia.image = f; break; } } catch (e) {}
  }
})();
function hukumShow() {
  let o = document.getElementById("hukum");
  if (!o) {
    o = document.createElement("div"); o.id = "hukum";
    o.innerHTML = '<div class="bgwrap"></div><div class="h1">HUKUM!</div><div class="h2">Tiger ka Hukum</div>';
    o.addEventListener("click", () => { clearTimeout(hukumShow.t); o.classList.remove("go"); o.querySelector(".bgwrap").innerHTML = ""; });   // tap to close
    document.body.appendChild(o);
  }
  const bg = o.querySelector(".bgwrap");
  bg.innerHTML = "";
  let vid = null, dur = 3.4;
  if (hukumMedia.video) {
    vid = document.createElement("video"); vid.className = "bgmedia"; vid.src = hukumMedia.video; vid.playsInline = true;
    bg.appendChild(vid); dur = Math.min(60, (hukumMedia.dur || 11) + 0.3);
  } else if (hukumMedia.image) {
    const im = document.createElement("img"); im.className = "bgmedia"; im.src = hukumMedia.image; bg.appendChild(im); dur = 4;
  }
  o.style.setProperty("--hd", dur + "s");
  o.classList.remove("go"); void o.offsetWidth; o.classList.add("go");   // restart the animation
  if (vid) vid.play().catch(() => { vid.muted = true; vid.play().catch(() => {}); });
  clearTimeout(hukumShow.t);
  hukumShow.t = setTimeout(() => { o.classList.remove("go"); bg.innerHTML = ""; }, dur * 1000 + 100);
  if (!vid) speak("Tiger ka hukum");
}

// ---- recording state machine ----
function setRecUI(on) { $("stage").classList.toggle("rec", on); }
function startRecording(now) {
  state = "recording"; buf = pre.slice(); startT = now; lastHandT = now; stillFor = 0; moved = 0;
  setChip(hukumArmed ? "Recording MVP sign…" : "Recording sign…", "rec"); setRecUI(true);
}
async function stopRecording(reason) {
  hukumRun = hukumArmed; hukumArmed = false; $("btnHukum").textContent = "MVP"; $("btnHukum").classList.remove("armed");
  btnRec.disabled = !running; setRecUI(false);
  state = "idle"; manual = false; btnRec.textContent = "Record one sign"; handRun = 0; pre = [];
  let clip;
  if (reason === "hold") clip = buf.slice();          // cut at the hold, keep the frames as they are
  else {
    // drop trailing frames without hands, keeping a small pad
    let last = buf.length - 1;
    while (last > 0 && !isActive(buf[last])) last--;
    clip = buf.slice(0, Math.min(buf.length, last + 1 + PAD));
  }
  buf = [];
  const handFrames = clip.filter(isActive).length;
  if (handFrames < MIN_HAND_FRAMES || clip.filter(hasHand).length < 4) { hukumRun = false; setChip(listenLabel(), "live"); return; }
  setChip("Reading sign…", "rec");
  lastInfo = `clip ${clip.length} frames, hand seen in ${clip.filter(hasHand).length}, hands up in ${handFrames}, both hands in ${clip.filter((x) => x[140] > 0 && x[141] > 0).length}`;
  console.log("CLIP", reason, lastInfo);
  await predict(clip);
  setChip(listenLabel(), "live");
}
const listenLabel = () => (!running ? "Camera off" : $("auto").checked ? (mode === "sent" && tokens.length ? "Next word…" : "Listening") : "Paused");

function onFrame(f, now, fr) {
  if (fileMode) { if (f) { buf.push(f); setChip("Reading video… " + buf.length + " frames", "rec"); } return; }
  const dt = (now - prevT) / 1000;
  const m = f ? motion(f, prevF, dt) : null;
  prevF = f; prevT = now;
  if (!f) {
    if (state === "idle") { handRun = 0; setChip(fr && fr.msg ? fr.msg : "Step into view"); }
    return;
  }
  const h = isActive(f);
  if (state === "idle") {
    pre.push(f); if (pre.length > PRE) pre.shift();
    if (needMotion && m !== null && m > MOVE) needMotion = false;
    handRun = h && fr.ok && !needMotion ? handRun + 1 : 0;
    if ($("auto").checked && handRun >= START_FRAMES) startRecording(now);
    else {
      // sentence mode: hands down long enough after the last word finishes the sentence
      if (mode === "sent" && tokens.length && !h && (now - lastWordT) / 1000 > SENT_END) finishSentence();
      else setChip(!fr.ok ? fr.msg : !$("auto").checked ? "Paused" : h ? "Hands up" : listenLabel(), fr.ok ? "live" : "");
    }
  } else {
    buf.push(f);
    if (h) lastHandT = now;
    if (mode === "sent") lastWordT = now;               // a sign in progress keeps the sentence open
    const quiet = (now - lastHandT) / 1000, dur = (now - startT) / 1000;
    if (m !== null) { stillFor = m < STILL ? stillFor + dt : 0; if (m > MOVE) moved += dt; }
    const stopAfter = mode === "sent" ? STOP_SENT : STOP_WORD;
    if (!manual && quiet > stopAfter) stopRecording("quiet");
    else if (!manual && mode === "sent" && pauseStyle() === "hold" && (now - startT) / 1000 >= MIN_SIGN_S && moved >= MIN_MOVED_S && stillFor >= HOLD_S) {
      needMotion = true; stopRecording("hold");
    } else if (dur > MAX_SECONDS) stopRecording("max");
  }
}

// ---- drawing ----
function draw(hr, pr) {
  if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!$("showDots").checked) return;
  ctx.fillStyle = "#3BB3A3";
  for (const lm of hr.landmarks || []) for (const p of lm) {
    ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 3, 0, 7); ctx.fill();
  }
  ctx.fillStyle = "#F0A43A";
  if (pr.landmarks && pr.landmarks[0]) for (const i of POSE_IDX) {
    const p = pr.landmarks[0][i];
    ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, 7); ctx.fill();
  }
}

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const ts = ++tsCounter * 33;                       // strictly increasing timestamps
    const hr = hand.detectForVideo(video, ts), pr = pose.detectForVideo(video, ts);
    draw(hr, pr);
    const fr = framing(pr);
    if (!fileMode) {
      $("guide").classList.toggle("ok", fr.ok);
      $("frameHint").textContent = fr.ok ? (mode === "sent" ? "Good position. Sign a word, lower your hands, sign the next." : "Good position. Sign, then pause.") : fr.msg;
    }
    onFrame(frameFeatures(hr, pr, video.videoWidth / video.videoHeight), performance.now(), fr);
  }
  requestAnimationFrame(loop);
}

// ---- controls ----
async function startCamera() {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false });
  } catch (e) { setChip("Camera blocked. Allow camera access, then reload.", "err"); btnCam.textContent = "Start camera"; return; }
  await video.play();
  running = true; btnCam.textContent = "Stop camera"; btnRec.disabled = false; btnListen.disabled = false; $("btnHukum").disabled = false;
  setChip(listenLabel(), "live"); syncListen();
  $("guide").classList.remove("off");
  requestAnimationFrame(loop);
}
function stopCamera() {
  running = false; if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
  btnCam.textContent = "Start camera"; btnRec.disabled = true; btnListen.disabled = true; $("btnHukum").disabled = true;
  setChip("Camera off"); $("guide").classList.add("off"); setRecUI(false);
}
btnCam.onclick = async () => { if (running) stopCamera(); else await startCamera(); };
function syncListen() {
  const on = $("auto").checked;
  btnListen.textContent = on ? "Pause" : "Start listening";
  btnListen.classList.toggle("paused", !on);
  if (running && state === "idle") setChip(listenLabel(), "live");
}
btnListen.onclick = () => { $("auto").checked = !$("auto").checked; syncListen(); };
$("auto").onchange = syncListen;
btnRec.onclick = () => {
  if (state === "idle") { manual = true; startRecording(performance.now()); btnRec.textContent = "Stop and translate"; }
  else stopRecording("button");
};
$("btnHukum").onclick = () => {
  if (!running) return;
  if (state === "recording" && !hukumArmed) { state = "idle"; buf = []; pre = []; handRun = 0; setRecUI(false); }   // drop an automatic capture in progress
  if (state === "idle") {            // press, sign, press again
    hukumArmed = true; manual = true; startRecording(performance.now());
    $("btnHukum").textContent = "Stop"; $("btnHukum").classList.add("armed"); btnRec.disabled = true;
  } else if (hukumArmed) stopRecording("button");
};
$("btnClear").onclick = () => { $("history").innerHTML = ""; };

function setMode(m) {
  mode = m; store.set("isl.mode", m);
  $("modeSent").setAttribute("aria-checked", m === "sent"); $("modeWord").setAttribute("aria-checked", m === "word");
  $("sentView").hidden = m !== "sent"; $("wordView").hidden = m !== "word";
  if (m === "word") finishSentence();
}
$("modeSent").onclick = () => setMode("sent");
$("modeWord").onclick = () => setMode("word");
setMode(mode);

$("btnSettings").onclick = () => $("settings").showModal();
$("thresh").oninput = () => { $("threshOut").textContent = $("thresh").value + "%"; store.set("isl.thresh", $("thresh").value); };
$("thresh").value = store.get("isl.thresh", "50"); $("threshOut").textContent = $("thresh").value + "%";
document.querySelectorAll('input[name="pauseStyle"]').forEach((r) => {
  if (r.value === store.get("isl.pause", "lower")) r.checked = true;
  r.onchange = () => store.set("isl.pause", pauseStyle());
});

window.__isl = { get state() { return state; }, get tokens() { return tokens; } };   // for debugging in the console
init().catch((e) => { setChip("Failed to load. Check your internet connection and use Chrome.", "err"); console.error(e); });

// ---- test with a video file (same pipeline as the camera) ----
$("btnFile").onclick = () => { $("settings").close(); $("fileIn").click(); };
$("fileIn").onchange = async (e) => {
  const file = e.target.files[0]; if (!file) return;
  if (running && video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); }
  video.srcObject = null; video.src = URL.createObjectURL(file); video.loop = false;
  fileMode = true; buf = []; state = "idle"; running = true; lastVideoTime = -1; $("guide").classList.add("off");
  btnCam.textContent = "Start camera"; btnRec.disabled = true; $("btnHukum").disabled = true;
  await video.play();
  requestAnimationFrame(loop);
  video.onended = async () => {
    running = false; fileMode = false; lastInfo = "";
    const full = buf.slice(); buf = [];
    setChip("Reading sign…", "rec");
    const top = await predict(full, false);
    showResult(top);
    console.log("FILE TEST", file.name, "frames", full.length, labels[top[0][1]], top[0][0].toFixed(2));
    setChip("Video done. Press Start camera to go live.");
    e.target.value = "";
  };
};

// ---- save the last clip (32 x 142) as JSON, for debugging ----
$("btnSave").onclick = () => {
  if (!lastClip) return;
  const label = $("clipLabel").value.trim() || "unlabelled";
  const blob = new Blob([JSON.stringify({ label, frames: T, features: NF, data: Array.from(lastClip) })], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${label.replace(/[^a-z0-9]+/gi, "_")}_${Date.now()}.json`;
  a.click();
};

// Browsers only allow speech after the first tap on the page. Unlock it with a silent utterance.
const unlockVoice = () => {
  try { speechSynthesis.speak(new SpeechSynthesisUtterance("")); } catch (e) {}
  removeEventListener("click", unlockVoice); removeEventListener("keydown", unlockVoice);
};
addEventListener("click", unlockVoice); addEventListener("keydown", unlockVoice);

// ---- collect mode: record your own examples, then download them for retraining ----
const collected = [];
function renderCollect() {
  const counts = {};
  collected.forEach((c) => { counts[c.label] = (counts[c.label] || 0) + 1; });
  $("btnDl").textContent = `Download clips (${collected.length})`;
  $("btnDl").disabled = !collected.length; $("btnUndo").disabled = !collected.length;
  $("counts").textContent = Object.entries(counts).map(([k, v]) => `${k}: ${v}`).join("   |   ");
}
function addCollected(clip) {
  const label = $("collectNew").value.trim() || $("collectWord").value;   // typed new word wins over the list
  collected.push({ label, data: Array.from(clip, (v) => +v.toFixed(5)) });
  const n = collected.filter((c) => c.label === label).length;
  setChip(`Saved "${label}" #${n}`, "live"); caption(`Saved ${label}`, `#${n}`);
  $("collectInfo").textContent = `Saved "${label}" #${n}.  [${lastInfo}]  Wrong sign? Press Undo last.`;
  renderCollect();
}
$("btnUndo").onclick = () => { collected.pop(); renderCollect(); };
$("btnDl").onclick = () => {
  const blob = new Blob([JSON.stringify({ format: "isl-clips-v1", frames: T, features: NF, clips: collected })], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `clips_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.json`;
  a.click();
};
addEventListener("beforeunload", (e) => { if (collected.length) { e.preventDefault(); e.returnValue = ""; } });
