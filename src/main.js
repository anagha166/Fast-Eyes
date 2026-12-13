import { featuresFrom, averageFeatures, featureRange, featureDistance, featureSpread } from "./gaze/features.js?v=3";
import { fitRidge, meanError } from "./gaze/regression.js?v=2";
import { createTracker } from "./gaze/tracker.js";
import {
  MIN_STUDY_MS,
  createStudy,
  describeLook,
  paintHeat,
} from "./attention/heatmap.js?v=7";

const CALIBRATION_POINTS = 9;
const SETTLE_MS = 900;
const STABLE_FRAMES = 8;
const STABLE_RANGE = 0.04;
const MIN_SHIFT = 0.004;
const SHIFT_WAIT_MS = 4000;

const titleEl = document.querySelector("#title");
const statusEl = document.querySelector("#status");
const taskInput = document.querySelector("#task");
const stimulus = document.querySelector("#stimulus");
const heat = document.querySelector("#heat");
const approxEl = document.querySelector("#approx");
const statsEl = document.querySelector("#stats");
const findingEl = document.querySelector("#finding");
const noteEl = document.querySelector("#note");
const cameraButton = document.querySelector("#camera");
const startButton = document.querySelector("#start");
const startLabel = startButton.querySelector("span");
const cameraLabel = cameraButton.querySelector("span");
const dotButton = document.querySelector("#dot-toggle");
const fileInput = document.querySelector("#file");
const gazeEl = document.querySelector("#gaze");
const preview = document.querySelector("#preview");
const calib = document.querySelector("#calib");
const calibStatus = document.querySelector("#calib-status");
const calibDot = document.querySelector("#calib-dot");
const calibCancel = document.querySelector("#calib-cancel");

const study = createStudy();

let stage = "setup";
let source = "mouse";
let showDot = false;
let revealFit = false;
let mouse = null;
let model = null;
let tracker = null;
let cameraPromise = null;
let cameraGeneration = 0;
let loopMode = "idle";
let calibration = null;
let imageUrl = "";
let shownSecond = -1;

document.addEventListener("pointermove", (event) => {
  mouse = { x: event.clientX, y: event.clientY };
});
document.addEventListener("pointerleave", () => {
  mouse = null;
});

cameraButton.addEventListener("click", onCameraClick);
calibCancel.addEventListener("click", cancelCalibration);
startButton.addEventListener("click", onStartClick);
dotButton.addEventListener("click", () => {
  showDot = !showDot;
  dotButton.setAttribute("aria-pressed", String(showDot));
  dotButton.setAttribute("aria-label", showDot ? "Gaze dot on" : "Gaze dot off");
  if (!showDot) gazeEl.hidden = true;
});
fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) showImage(URL.createObjectURL(file), file.name.replace(/\.[^.]+$/, ""));
});
stimulus.addEventListener("error", () => {
  setStatus("error", "That image could not be opened.");
});

requestAnimationFrame(frame);

function showImage(url, name) {
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = url.startsWith("blob:") ? url : "";
  if (stage === "watching") stage = "setup";
  showStart();
  clearResults();
  titleEl.textContent = name || "Image";
  stimulus.src = url;
  setStatus("setup", "Turn the camera on, press Start, and look for 20 seconds.");
}

function frame(now) {
  let sample = null;
  if (tracker && (source === "eyes" || loopMode === "calibrate")) {
    sample = tracker.sample();
  }

  if (loopMode === "calibrate" && calibration) {
    calibration.onSample(sample, now);
    placeDot(model ? currentGaze(sample) : null);
  } else if (stage === "watching") {
    const gaze = currentGaze(sample);
    study.sample(gaze, stimulus.getBoundingClientRect(), now);
    if (study.finished(now)) finishStudy(now);
    else paintCountdown(now);
    placeDot(gaze);
  } else {
    placeDot(currentGaze(sample));
  }

  requestAnimationFrame(frame);
}

let lastGaze = null;
let lastGazeAt = 0;

function currentGaze(sample) {
  if (source === "mouse") return mouse;
  if (!sample || !model) return null;
  const features = featuresFrom(sample.landmarks);
  if (!features) {
    if (lastGaze && performance.now() - lastGazeAt < 280) return lastGaze;
    return null;
  }
  const predicted = model.predict(features);
  if (!Number.isFinite(predicted.x) || !Number.isFinite(predicted.y)) return null;
  const smoothed = smooth(predicted);
  lastGaze = smoothed;
  lastGazeAt = performance.now();
  return smoothed;
}

const recent = [];
function smooth(point) {
  recent.push(point);
  if (recent.length > 3) recent.shift();
  const xs = recent.map((item) => item.x).sort((a, b) => a - b);
  const ys = recent.map((item) => item.y).sort((a, b) => a - b);
  const mid = xs.length >> 1;
  return { x: xs[mid], y: ys[mid] };
}

function beginWatch() {
  if (!stimulus.complete || stimulus.naturalWidth < 2) {
    setStatus("setup", "Open an image first.");
    showStart();
    return;
  }
  revealFit = false;
  showDot = false;
  dotButton.setAttribute("aria-pressed", "false");
  dotButton.setAttribute("aria-label", "Gaze dot off");
  gazeEl.hidden = true;
  clearResults();
  taskInput.readOnly = true;
  noteEl.hidden = true;
  study.start(performance.now());
  stage = "watching";
  shownSecond = -1;
  showStop();
  paintCountdown(performance.now());
}

function paintCountdown(now) {
  const second = Math.ceil(study.remaining(now) / 1000);
  if (second === shownSecond) return;
  shownSecond = second;
  const clock = `${Math.floor(second / 60)}:${String(second % 60).padStart(2, "0")}`;
  const question = taskInput.value.trim();
  setStatus("watching", question ? `${clock} left. ${question}` : `${clock} left.`);
}

function finishStudy(now) {
  if (study.elapsed(now) < MIN_STUDY_MS) {
    setStatus("watching", "Keep looking a little longer, then press Stop.");
    return;
  }
  stage = "results";
  taskInput.readOnly = false;
  showStart();
  const snapshot = study.snapshot();
  heat.hidden = false;
  approxEl.hidden = false;
  paintHeat(heat, snapshot.hits);
  statsEl.hidden = false;
  noteEl.hidden = true;
  findingEl.textContent = describeLook(snapshot);
  setStatus("results", "Press Start to run it again.");
}

function clearResults() {
  heat.hidden = true;
  approxEl.hidden = true;
  const ctx = heat.getContext("2d");
  ctx?.clearRect(0, 0, heat.width, heat.height);
  statsEl.hidden = true;
  noteEl.hidden = false;
  findingEl.textContent = "";
  taskInput.readOnly = false;
}

function showStart() {
  startButton.dataset.state = "start";
  startLabel.textContent = "Start";
  startButton.setAttribute("aria-label", "Start");
}

function showStop() {
  startButton.dataset.state = "stop";
  startLabel.textContent = "Stop";
  startButton.setAttribute("aria-label", "Stop");
}

function onStartClick() {
  if (stage === "watching") {
    finishStudy(performance.now());
    return;
  }
  if (source === "eyes" && !model) {
    startCalibration();
    return;
  }
  beginWatch();
}

function onCameraClick() {
  if (source === "eyes" || loopMode === "calibrate") {
    if (loopMode === "calibrate") cancelCalibration();
    source = "mouse";
    recent.length = 0;
    setCameraUi(false);
    return;
  }
  source = "eyes";
  setCameraUi(true);
  if (!model) {
    startCalibration();
    return;
  }
  ensureCamera().catch((error) => {
    if (error?.name === "AbortError" || source !== "eyes") return;
    source = "mouse";
    setCameraUi(false);
    setStatus(stage, cameraMessage(error));
  });
}

function setCameraUi(on) {
  cameraButton.setAttribute("aria-pressed", String(on));
  cameraButton.setAttribute("aria-label", on ? "Camera on" : "Camera off");
  cameraLabel.textContent = on ? "On" : "Off";
  if (!on) stopCamera();
  else preview.classList.toggle("live", Boolean(preview.srcObject));
}

function stopCamera() {
  cameraGeneration += 1;
  const stream = preview.srcObject;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  preview.srcObject = null;
  preview.classList.remove("live", "shown");
  tracker?.close?.();
  tracker = null;
  cameraPromise = null;
  model = null;
  lastGaze = null;
  recent.length = 0;
  revealFit = false;
}

function placeDot(gaze) {
  if (!gaze || stage === "results" || (!showDot && !revealFit)) {
    gazeEl.hidden = true;
    return;
  }
  gazeEl.hidden = false;
  gazeEl.style.left = `${gaze.x}px`;
  gazeEl.style.top = `${gaze.y}px`;
}

function setStatus(mode, text) {
  statusEl.dataset.mode = mode;
  statusEl.textContent = text;
}

async function startCalibration() {
  if (loopMode === "calibrate") return;
  if (stage === "watching") stage = "setup";
  showStart();
  clearResults();
  calib.hidden = false;
  preview.classList.add("shown");
  calibDot.hidden = true;
  calibStatus.textContent = "Starting the camera…";
  loopMode = "calibrate";
  try {
    await ensureCamera();
  } catch (error) {
    if (loopMode !== "calibrate") return;
    const message = cameraMessage(error);
    calibStatus.textContent = message;
    loopMode = "idle";
    setStatus("setup", message);
    return;
  }
  if (loopMode !== "calibrate") return;
  calibration = createCalibration();
}

function cancelCalibration() {
  calibration = null;
  loopMode = "idle";
  calib.hidden = true;
  calibDot.hidden = true;
  preview.classList.remove("shown");
  if (model) {
    source = "eyes";
    setCameraUi(true);
  } else {
    source = "mouse";
    setCameraUi(false);
  }
}

function createCalibration() {
  const points = gridPoints();
  const samples = [];
  let index = 0;
  let bag = [];
  let shownAt = performance.now();
  let cancelled = false;
  showPoint(points[0]);

  return {
    onSample(sample, now) {
      if (cancelled) return;
      const features = sample ? featuresFrom(sample.landmarks) : null;
      if (!features) {
        bag = [];
        calibStatus.textContent = "Looking for your eyes. Face the camera, and keep your face in the preview.";
        return;
      }
      if (now - shownAt < SETTLE_MS) {
        bag = [];
        calibStatus.textContent = `Look at the dot with your eyes, not your head. ${index + 1} of ${points.length}`;
        return;
      }
      bag.push(features);
      if (bag.length > STABLE_FRAMES) bag.shift();
      const range = featureRange(bag);
      const heldLongEnough = now - shownAt > SETTLE_MS + 3500;
      const stillMoving = range > STABLE_RANGE && (!heldLongEnough || range > 0.12);
      if (bag.length < STABLE_FRAMES || stillMoving) {
        calibStatus.textContent = `Hold your eyes on the dot. ${index + 1} of ${points.length}`;
        return;
      }
      const averaged = averageFeatures(bag);
      const previous = samples.at(-1)?.features;
      const moved = !previous || featureDistance(irisFeatures(averaged), irisFeatures(previous)) >= MIN_SHIFT;
      if (!moved && now - shownAt < SETTLE_MS + SHIFT_WAIT_MS) {
        calibStatus.textContent = "Move only your eyes to this dot.";
        return;
      }
      samples.push({ features: averaged, x: points[index].x, y: points[index].y });
      index += 1;
      bag = [];
      if (samples.length >= 4) {
        model = fitRidge(samples, 0.15);
        recent.length = 0;
        lastGaze = null;
      }
      if (index >= points.length) {
        finish(samples);
        return;
      }
      shownAt = now;
      showPoint(points[index]);
    },
  };

  function finish(collected) {
    cancelled = true;
    const spread = featureSpread(collected.map((sample) => ({ features: irisFeatures(sample.features) })));
    const fitted = fitRidge(collected, 0.05);
    const error = meanError(fitted, collected);
    const limit = Math.hypot(window.innerWidth, window.innerHeight) * 0.09;
    if (spread < 0.008) {
      model = null;
      calibStatus.textContent = "The camera didn't see your eyes move. Look at each dot with your eyes, then press Cancel and turn the camera on again.";
      return;
    }
    if (error > limit) {
      model = null;
      calibStatus.textContent = "That pass didn't line up. Press Cancel, turn the camera on again, and hold each dot a little longer.";
      return;
    }
    model = fitted;
    recent.length = 0;
    lastGaze = null;
    source = "eyes";
    revealFit = true;
    showDot = true;
    dotButton.setAttribute("aria-pressed", "true");
    dotButton.setAttribute("aria-label", "Gaze dot on");
    setCameraUi(true);
    calibration = null;
    loopMode = "idle";
    calib.hidden = true;
    calibDot.hidden = true;
    preview.classList.remove("shown");
    preview.play().catch(() => {});
    showStart();
    setStatus("setup", "The ring should sit where you are looking. Press Start when it does. Turn the camera off and on to calibrate again.");
  }
}

function irisFeatures(features) {
  return features.slice(0, 4);
}

function showPoint(point) {
  calibDot.hidden = false;
  calibDot.style.left = `${point.x}px`;
  calibDot.style.top = `${point.y}px`;
}

function gridPoints() {
  const xs = [0.18, 0.5, 0.82];
  const ys = [0.22, 0.5, 0.78];
  const points = [];
  for (const y of ys) {
    for (const x of xs) points.push({ x: x * window.innerWidth, y: y * window.innerHeight });
  }
  return points.slice(0, CALIBRATION_POINTS);
}

async function ensureCamera() {
  if (tracker) return;
  const generation = cameraGeneration;
  if (!cameraPromise) {
    cameraPromise = (async () => {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      if (generation !== cameraGeneration) {
        stream.getTracks().forEach((track) => track.stop());
        throw Object.assign(new Error("Camera turned off."), { name: "AbortError" });
      }
      preview.srcObject = stream;
      preview.classList.add("live");
      calibStatus.textContent = "Waiting for a picture from the camera…";
      const videoReady = rejectAfter(8000, "The camera isn't sending a picture.");
      try {
        await Promise.race([preview.play(), videoReady]);
      } catch (error) {
        stream.getTracks().forEach((track) => track.stop());
        preview.srcObject = null;
        preview.classList.remove("live");
        throw error;
      } finally {
        videoReady.cancel();
      }
      if (generation !== cameraGeneration) {
        stream.getTracks().forEach((track) => track.stop());
        preview.srcObject = null;
        preview.classList.remove("live");
        throw Object.assign(new Error("Camera turned off."), { name: "AbortError" });
      }
      calibStatus.textContent = "Loading the eye model…";
      try {
        tracker = await createTracker(preview);
      } catch (error) {
        stream.getTracks().forEach((track) => track.stop());
        preview.srcObject = null;
        preview.classList.remove("live");
        throw Object.assign(new Error("The eye model could not be loaded."), { name: "ModelError", cause: error });
      }
      if (generation !== cameraGeneration) {
        tracker?.close?.();
        tracker = null;
        stream.getTracks().forEach((track) => track.stop());
        preview.srcObject = null;
        preview.classList.remove("live");
        throw Object.assign(new Error("Camera turned off."), { name: "AbortError" });
      }
    })();
  }
  const pending = cameraPromise;
  try {
    await pending;
  } catch (error) {
    if (cameraPromise === pending) cameraPromise = null;
    throw error;
  }
}

function rejectAfter(ms, message) {
  let timer = 0;
  const promise = new Promise((_, reject) => {
    timer = window.setTimeout(() => {
      reject(Object.assign(new Error(message), { name: "TimeoutError" }));
    }, ms);
  });
  promise.cancel = () => window.clearTimeout(timer);
  return promise;
}

function cameraMessage(error) {
  if (error?.name === "NotAllowedError") return "Camera permission was blocked. Turn it off and press Start to use the pointer.";
  if (error?.name === "NotFoundError") return "No camera was found. Turn it off and press Start to use the pointer.";
  if (error?.name === "TimeoutError" || error?.name === "ModelError") {
    return `${error.message} Turn the camera off and press Start to use the pointer.`;
  }
  return "The camera could not start. Turn it off and press Start to use the pointer.";
}
