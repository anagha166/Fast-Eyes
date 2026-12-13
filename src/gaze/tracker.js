const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export async function createTracker(video) {
  const { FaceLandmarker, FilesetResolver } = await import(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs"
  );
  const vision = await FilesetResolver.forVisionTasks(WASM);
  const landmarker = await createLandmarker(FaceLandmarker, vision);
  let lastTimestamp = -1;

  return {
    sample() {
      if (video.readyState < 2) return null;
      let timestamp = performance.now();
      if (timestamp <= lastTimestamp) timestamp = lastTimestamp + 1;
      lastTimestamp = timestamp;
      const result = landmarker.detectForVideo(video, timestamp);
      const landmarks = result.faceLandmarks?.[0];
      if (!landmarks) return null;
      const matrix = result.facialTransformationMatrixes?.[0] ?? null;
      return { landmarks, matrix };
    },
    close() {
      landmarker.close();
    },
  };
}

async function createLandmarker(FaceLandmarker, vision) {
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFacialTransformationMatrixes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(vision, options("GPU"));
  } catch {
    return FaceLandmarker.createFromOptions(vision, options("CPU"));
  }
}
