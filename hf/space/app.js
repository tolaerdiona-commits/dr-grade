// DR Grade browser demo. Not for clinical use.
// Loads model.onnx + config.json from the Hugging Face model repo and runs everything
// client-side with onnxruntime-web: the photo never leaves the browser.
import {
  applyThresholds,
  cornGrade,
  overlayCam,
  preprocess,
  rgbaToRgb,
  toCHW,
} from "./preprocess.js";

// Pinned to one model-repo commit, so a later upload cannot silently change the demo.
const MODEL_REVISION = "4980f1a605a22c7b4e5b8c9112058017e91cf094"; // v2 (v1: tag v1 = 3ba0037)
const MODEL_REPO = `https://huggingface.co/erdionatola/dr-grade-efficientnet-b0/resolve/${MODEL_REVISION}/`;
const GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"];
const MIN_SIDE = 32;

const $ = (id) => document.getElementById(id);
let session = null;
let config = null;

// `?model=/path/` may point at same-origin files only (the CI smoke test serves a tiny
// model locally). Anything else falls back to the published model.
function modelBase() {
  const param = new URLSearchParams(location.search).get("model");
  if (param) {
    const url = new URL(param, location.href);
    if (url.origin === location.origin) return url.href.replace(/\/?$/, "/");
  }
  return MODEL_REPO;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function setBusy(busy) {
  $("file").disabled = busy;
  for (const b of document.querySelectorAll("#examples button")) b.disabled = busy;
}

function pct(v) {
  return `${(Math.min(Math.max(v, 0), 4) / 4) * 100}%`;
}

function isCorn() {
  return config.loss === "corn";
}

function renderAbout() {
  const m = config.test_metrics;
  let text;
  if (isCorn()) {
    text =
      "EfficientNet-B0 with a CORN ordinal head, trained on APTOS 2019 (non-commercial use only). " +
      "It outputs P(grade > k) for k = 0-3; the grade is the number of these above 0.5, " +
      "and the score is the expected grade.";
  } else {
    const t = config.thresholds.map((x) => x.toFixed(2)).join(", ");
    text =
      "EfficientNet-B0 with a regression head, trained on APTOS 2019 (non-commercial use only). " +
      `The score is rounded to a grade with thresholds ${t}, tuned on validation.`;
  }
  if (m) {
    text +=
      ` Held-out test (${m.n} images): QWK ${m.qwk.toFixed(3)}, referable-DR (grade ≥ 2) ` +
      `sensitivity ${(100 * m.referable_sensitivity).toFixed(1)}%, ` +
      `specificity ${(100 * m.referable_specificity).toFixed(1)}%.`;
  }
  $("about").textContent = text;
  $("score-label").textContent = isCorn() ? "Score (expected grade)" : "Score (before rounding)";
  $("ticks").replaceChildren(
    ...(config.thresholds || []).map((th) => {
      const tick = document.createElement("div");
      tick.className = "tick";
      tick.style.left = pct(th);
      return tick;
    }),
  );
}

async function renderExamples() {
  let examples = [];
  try {
    const resp = await fetch("examples.json");
    if (resp.ok) examples = await resp.json();
  } catch {
    return;
  }
  const box = $("examples");
  for (const ex of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = session === null;
    const img = document.createElement("img");
    img.src = `examples/${ex.file}`;
    img.alt = ex.title;
    img.addEventListener("error", () => button.remove()); // file not deployed
    button.append(img, ex.title);
    button.addEventListener("click", async () => {
      const resp = await fetch(`examples/${ex.file}`);
      grade(await resp.blob(), ex.title);
    });
    box.append(button);
  }
  if (examples.length) {
    const items = examples
      .map(
        (e) =>
          `<li><em>${e.title}</em>: ${e.author}, ${e.license} (<a href="${e.source}">source</a>)</li>`,
      )
      .join("");
    $("credits").innerHTML =
      "<p class='credits-note'><strong>Example photos</strong> are not from the training data. " +
      "They come from other cameras than APTOS, and the model can under-grade them (it calls " +
      "the proliferative example mild): an example of the domain-shift limitation above, " +
      "not a reference result.</p>" +
      `<ul>${items}</ul>`;
  }
}

function draw(canvas, rgba, size) {
  canvas.width = size;
  canvas.height = size;
  canvas.getContext("2d").putImageData(new ImageData(rgba, size, size), 0, 0);
}

async function grade(blob, name) {
  if (!session) return;
  setBusy(true);
  setStatus(`Grading ${name}…`);
  try {
    let bitmap;
    try {
      // No colour management: OpenCV (training and evaluation) ignores ICC profiles too.
      bitmap = await createImageBitmap(blob, {
        colorSpaceConversion: "none",
        premultiplyAlpha: "none",
      });
    } catch {
      throw new Error("This file is not an image the browser can read.");
    }
    const { width, height } = bitmap;
    if (Math.min(width, height) < MIN_SIDE) {
      throw new Error(`Image too small: ${width}x${height} px.`);
    }
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const rgb = rgbaToRgb(ctx.getImageData(0, 0, width, height).data, width, height);

    const size = config.image_size;
    const image = preprocess(rgb, size);
    const input = new ort.Tensor("float32", toCHW(image), [1, 3, size, size]);
    const t0 = performance.now();
    const out = await session.run({ image: input });
    const seconds = (performance.now() - t0) / 1000;
    const score = out.score.data[0];
    const cam = out.cam.data;
    const g = isCorn() ? cornGrade(out.cumprobs.data) : applyThresholds(score, config.thresholds);

    $("grade").textContent = `${g} · ${GRADE_NAMES[g]}`;
    $("score").textContent = score.toFixed(2);
    $("marker").style.left = pct(score);
    $("probs").hidden = !isCorn();
    if (isCorn()) {
      const p = Array.from(out.cumprobs.data, (v, k) => `P(grade > ${k}) ${v.toFixed(2)}`);
      $("probs").textContent = `${p.join(" · ")}. Grade = how many are above 0.50.`;
    }
    draw($("input"), overlayCam(image, new Float32Array(size * size), 0), size);
    draw($("overlay"), overlayCam(image, cam), size);
    const result = $("result");
    result.hidden = false;
    result.dataset.state = "done";
    result.dataset.score = String(score);
    result.dataset.grade = String(g);
    setStatus(`Graded ${name} in ${seconds.toFixed(1)} s.`);
  } catch (err) {
    setStatus(err.message || String(err), true);
  } finally {
    setBusy(false);
  }
}

async function init() {
  const base = modelBase();
  const examplesReady = renderExamples();
  try {
    const resp = await fetch(`${base}config.json`);
    if (!resp.ok) throw new Error(`config.json: HTTP ${resp.status}`);
    config = await resp.json();
    renderAbout();
    session = await ort.InferenceSession.create(`${base}model.onnx`, {
      executionProviders: ["wasm"],
    });
  } catch (err) {
    setStatus(`Could not load the model: ${err.message || err}`, true);
    return;
  }
  await examplesReady;
  setBusy(false);
  setStatus("Model ready. Choose a photo or an example.");
  document.body.dataset.ready = "true";
}

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) grade(file, file.name);
  e.target.value = ""; // allow choosing the same file again
});

init();
