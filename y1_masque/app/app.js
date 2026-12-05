const MODEL_PATH = "./best.onnx";
const INPUT_SIZE = 640; // Doit correspondre à imgsz dans exporter_onnx.py
const IOU_THRESHOLD = 0.45;
const CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"];
const LABELS_FR = {
  with_mask: "avec masque",
  without_mask: "sans masque",
  mask_weared_incorrect: "masque mal porté"
};
const COLORS = {
  with_mask: "#22c55e",
  without_mask: "#ef4444",
  mask_weared_incorrect: "#f59e0b"
};

const imageInput = document.getElementById("imageInput");
const confSlider = document.getElementById("confSlider");
const confValue = document.getElementById("confValue");
const statusEl = document.getElementById("status");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let session = null;
let currentImage = null;

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
  if (currentImage && session) {
    runDetection(currentImage);
  }
});

imageInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      currentImage = img;
      // Affiche immédiatement l'image choisie sur le canvas
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (session) {
        runDetection(img);
      } else {
        statusEl.textContent = "Image chargée. En attente de la fin du téléchargement du modèle...";
      }
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
});

async function fetchModelWithProgress(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} (${response.statusText})`);
  }

  const contentLength = response.headers.get("content-length");
  const total = contentLength ? parseInt(contentLength, 10) : 0;

  if (!response.body) {
    const buf = await response.arrayBuffer();
    return new Uint8Array(buf);
  }

  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;

    const mbDone = (received / (1024 * 1024)).toFixed(1);
    if (total > 0) {
      const mbTotal = (total / (1024 * 1024)).toFixed(1);
      statusEl.textContent = `Téléchargement du modèle ONNX : ${mbDone} / ${mbTotal} Mo...`;
    } else {
      statusEl.textContent = `Téléchargement du modèle ONNX : ${mbDone} Mo reçus...`;
    }
  }

  const modelBytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    modelBytes.set(chunk, offset);
    offset += chunk.length;
  }
  return modelBytes;
}

async function initModel() {
  try {
    statusEl.textContent = "Connexion au serveur pour télécharger best.onnx...";
    const modelBytes = await fetchModelWithProgress(MODEL_PATH);

    statusEl.textContent = "Initialisation du moteur ONNX dans le navigateur...";
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"]
    });

    if (currentImage) {
      runDetection(currentImage);
    } else {
      statusEl.textContent = "Modèle prêt ! Sélectionnez une image.";
    }
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Erreur lors du chargement de best.onnx : " + err.message;
  }
}

function preprocessImage(img) {
  const offscreen = document.createElement("canvas");
  offscreen.width = INPUT_SIZE;
  offscreen.height = INPUT_SIZE;
  const offCtx = offscreen.getContext("2d");
  offCtx.drawImage(img, 0, 0, INPUT_SIZE, INPUT_SIZE);

  const { data } = offCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const numPixels = INPUT_SIZE * INPUT_SIZE;
  const floatData = new Float32Array(3 * numPixels);

  for (let i = 0; i < numPixels; i++) {
    floatData[i] = data[i * 4] / 255.0;
    floatData[numPixels + i] = data[i * 4 + 1] / 255.0;
    floatData[2 * numPixels + i] = data[i * 4 + 2] / 255.0;
  }

  return new ort.Tensor("float32", floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

function iou(boxA, boxB) {
  const x1 = Math.max(boxA.x1, boxB.x1);
  const y1 = Math.max(boxA.y1, boxB.y1);
  const x2 = Math.min(boxA.x2, boxB.x2);
  const y2 = Math.min(boxA.y2, boxB.y2);

  const interArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, boxA.x2 - boxA.x1) * Math.max(0, boxA.y2 - boxA.y1);
  const areaB = Math.max(0, boxB.x2 - boxB.x1) * Math.max(0, boxB.y2 - boxB.y1);
  const unionArea = areaA + areaB - interArea;

  return unionArea > 0 ? interArea / unionArea : 0;
}

function nonMaxSuppression(boxes, iouThreshold) {
  boxes.sort((a, b) => b.score - a.score);
  const selected = [];

  for (const box of boxes) {
    let keep = true;
    for (const kept of selected) {
      if (box.classId === kept.classId && iou(box, kept) > iouThreshold) {
        keep = false;
        break;
      }
    }
    if (keep) selected.push(box);
  }
  return selected;
}

function decodeOutput(outputTensor, origWidth, origHeight, confThreshold) {
  const dims = outputTensor.dims;
  const data = outputTensor.data;
  const numChannels = dims[1];
  const numProposals = dims[2];
  const numClasses = numChannels - 4;

  const scaleX = origWidth / INPUT_SIZE;
  const scaleY = origHeight / INPUT_SIZE;
  const candidates = [];

  for (let i = 0; i < numProposals; i++) {
    let bestClass = 0;
    let bestScore = 0;

    for (let c = 0; c < numClasses; c++) {
      const score = data[(4 + c) * numProposals + i];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestScore >= confThreshold) {
      const cx = data[0 * numProposals + i];
      const cy = data[1 * numProposals + i];
      const w = data[2 * numProposals + i];
      const h = data[3 * numProposals + i];

      candidates.push({
        x1: Math.max(0, (cx - w / 2) * scaleX),
        y1: Math.max(0, (cy - h / 2) * scaleY),
        x2: Math.min(origWidth, (cx + w / 2) * scaleX),
        y2: Math.min(origHeight, (cy + h / 2) * scaleY),
        score: bestScore,
        classId: bestClass,
        classKey: CLASSES[bestClass] || `classe_${bestClass}`
      });
    }
  }

  return nonMaxSuppression(candidates, IOU_THRESHOLD);
}

function drawDetections(img, detections) {
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const lineWidth = Math.max(2, Math.round(canvas.width / 250));
  const fontSize = Math.max(14, Math.round(canvas.width / 45));
  ctx.font = `bold ${fontSize}px Arial`;

  for (const det of detections) {
    const color = COLORS[det.classKey] || "#38bdf8";
    const labelFr = LABELS_FR[det.classKey] || det.classKey;
    const text = `${labelFr} ${(det.score * 100).toFixed(0)}%`;

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.strokeRect(det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1);

    const textWidth = ctx.measureText(text).width;
    const labelHeight = fontSize + 8;
    const labelY = det.y1 >= labelHeight ? det.y1 - labelHeight : det.y1;

    ctx.fillStyle = color;
    ctx.fillRect(det.x1, labelY, textWidth + 10, labelHeight);

    ctx.fillStyle = "#000000";
    ctx.fillText(text, det.x1 + 5, labelY + fontSize + 2);
  }
}

async function runDetection(img) {
  const confThreshold = parseFloat(confSlider.value);
  statusEl.textContent = "Analyse en cours...";

  const t0 = performance.now();
  const inputTensor = preprocessImage(img);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const results = await session.run({ [inputName]: inputTensor });
  const detections = decodeOutput(
    results[outputName],
    img.naturalWidth || img.width,
    img.naturalHeight || img.height,
    confThreshold
  );

  drawDetections(img, detections);
  const elapsed = (performance.now() - t0).toFixed(0);
  statusEl.textContent = `${detections.length} détection(s) trouvée(s) en ${elapsed} ms.`;
}

initModel();