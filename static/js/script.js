const fileInput = document.getElementById("file-input");
const dropZone = document.getElementById("drop-zone");
const dropZoneText = document.getElementById("drop-zone-text");
const previewImg = document.getElementById("preview-img");
const submitBtn = document.getElementById("submit-btn");
const uploadForm = document.getElementById("upload-form");
const errorMsg = document.getElementById("error-msg");

const loadingSection = document.getElementById("loading");
const resultsSection = document.getElementById("results");
const originalImg = document.getElementById("original-img");
const resultsGrid = document.getElementById("results-grid");
const recommendationBox = document.getElementById("recommendation");
const recommendationName = document.getElementById("recommendation-name");
const recommendationReasons = document.getElementById("recommendation-reasons");

let selectedFile = null;

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    handleFile(fileInput.files[0]);
  }
});

function handleFile(file) {
  const allowed = ["image/png", "image/jpeg", "image/bmp"];
  if (!allowed.includes(file.type)) {
    showError("Unsupported file type. Please choose a PNG, JPG or BMP image.");
    return;
  }

  hideError();
  selectedFile = file;
  submitBtn.disabled = false;

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.classList.remove("hidden");
    dropZoneText.classList.add("hidden");
  };
  reader.readAsDataURL(file);
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.classList.remove("hidden");
}

function hideError() {
  errorMsg.classList.add("hidden");
}

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  hideError();
  resultsSection.classList.add("hidden");
  loadingSection.classList.remove("hidden");
  submitBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/denoise", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Something went wrong.");
    }

    renderResults(data);
  } catch (err) {
    showError(err.message);
  } finally {
    loadingSection.classList.add("hidden");
    submitBtn.disabled = false;
  }
});

function renderResults(data) {
  originalImg.src = `data:image/png;base64,${data.original_image_base64}`;

  resultsGrid.innerHTML = "";
  const bestMethod = data.recommendation ? data.recommendation.method : null;

  for (const [methodName, methodData] of Object.entries(data.methods)) {
    const card = document.createElement("div");
    card.className = "result-card" + (methodName === bestMethod ? " best" : "");

    const img = document.createElement("img");
    img.src = `data:image/png;base64,${methodData.image_base64}`;
    img.alt = methodName;

    const body = document.createElement("div");
    body.className = "card-body";

    const title = document.createElement("h3");
    title.textContent = methodName === bestMethod ? `${methodName} ⭐ Recommended` : methodName;
    body.appendChild(title);

    const m = methodData.metrics;
    body.appendChild(metricRow("Time", `${m.time_sec}s`));
    body.appendChild(metricRow("Sharpness", m.sharpness));
    body.appendChild(metricRow("Noise est.", m.noise_estimate));
    if (m.brisque !== null) body.appendChild(metricRow("BRISQUE", m.brisque));
    if (m.niqe !== null) body.appendChild(metricRow("NIQE", m.niqe));

    const downloadBtn = document.createElement("a");
    downloadBtn.className = "download-btn";
    downloadBtn.href = `/download/${methodData.download_name}`;
    downloadBtn.textContent = "Download";
    body.appendChild(downloadBtn);

    card.appendChild(img);
    card.appendChild(body);
    resultsGrid.appendChild(card);
  }

  if (data.recommendation && data.recommendation.method) {
    recommendationName.textContent = data.recommendation.method;
    recommendationReasons.innerHTML = "";
    data.recommendation.reasons.forEach((reason) => {
      const li = document.createElement("li");
      li.textContent = reason;
      recommendationReasons.appendChild(li);
    });
    recommendationBox.classList.remove("hidden");
  } else {
    recommendationBox.classList.add("hidden");
  }

  resultsSection.classList.remove("hidden");
}

function metricRow(label, value) {
  const row = document.createElement("div");
  row.className = "metric-row";
  const l = document.createElement("span");
  l.textContent = label;
  const v = document.createElement("span");
  v.textContent = value;
  row.appendChild(l);
  row.appendChild(v);
  return row;
}
