
const videoInput = document.getElementById("videoInput");
const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const stage = document.getElementById("videoStage");
const status = document.getElementById("status");
const selectionStatus = document.getElementById("selectionStatus");
const download = document.getElementById("download");
const processButton = document.getElementById("process");

let videoURL = null;
let selection = null;
let start = null;
let drawing = false;

function resizeCanvas() {
  const rect = video.getBoundingClientRect();
  if (!rect.width || !rect.height) return;

  canvas.width = Math.round(rect.width);
  canvas.height = Math.round(rect.height);
  canvas.style.width = rect.width + "px";
  canvas.style.height = rect.height + "px";

  drawSelection();
}

function drawSelection() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!selection) return;

  ctx.strokeStyle = "#43ff9b";
  ctx.lineWidth = 3;
  ctx.fillStyle = "rgba(67,255,155,0.12)";

  ctx.fillRect(
    selection.x,
    selection.y,
    selection.width,
    selection.height
  );

  ctx.strokeRect(
    selection.x,
    selection.y,
    selection.width,
    selection.height
  );
}

videoInput.addEventListener("change", () => {
  const file = videoInput.files[0];
  if (!file) return;

  if (videoURL) URL.revokeObjectURL(videoURL);

  videoURL = URL.createObjectURL(file);
  video.src = videoURL;

  selection = null;
  download.hidden = true;
  status.textContent = "";
  selectionStatus.textContent = "No object selected.";

  video.addEventListener("loadedmetadata", resizeCanvas, { once: true });
});

window.addEventListener("resize", resizeCanvas);

canvas.addEventListener("pointerdown", event => {
  if (!video.videoWidth || !video.paused) {
    selectionStatus.textContent = "Pause the video before selecting.";
    return;
  }

  const rect = canvas.getBoundingClientRect();

  start = {
    x: event.clientX - rect.left,
    y: event.clientY - rect.top
  };

  selection = {
    x: start.x,
    y: start.y,
    width: 0,
    height: 0
  };

  drawing = true;
  canvas.setPointerCapture(event.pointerId);
  drawSelection();
});

canvas.addEventListener("pointermove", event => {
  if (!drawing) return;

  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;

  selection = {
    x: Math.min(start.x, x),
    y: Math.min(start.y, y),
    width: Math.abs(x - start.x),
    height: Math.abs(y - start.y)
  };

  drawSelection();
});

function finishSelection() {
  if (!drawing) return;

  drawing = false;

  if (!selection || selection.width < 5 || selection.height < 5) {
    selection = null;
    selectionStatus.textContent = "Selection too small.";
  } else {
    selectionStatus.textContent =
      "Object selected. Ready for AI processing.";
  }

  drawSelection();
}

canvas.addEventListener("pointerup", finishSelection);
canvas.addEventListener("pointercancel", finishSelection);

document.getElementById("clear").onclick = () => {
  selection = null;
  drawSelection();
  selectionStatus.textContent = "Selection cleared.";
};

document.getElementById("prev").onclick = () => {
  video.pause();
  video.currentTime = Math.max(0, video.currentTime - 1 / 25);
};

document.getElementById("next").onclick = () => {
  video.pause();
  video.currentTime = Math.min(
    video.duration,
    video.currentTime + 1 / 25
  );
};

processButton.onclick = async () => {
  const file = videoInput.files[0];
  const backend = document.getElementById("backend")
    .value.trim().replace(/\/$/, "");

  if (!file) {
    status.textContent = "Upload a video first.";
    return;
  }

  if (!selection) {
    status.textContent = "Select an object first.";
    return;
  }

  if (!backend) {
    status.textContent = "Enter your backend URL.";
    return;
  }

  const sx = video.videoWidth / canvas.width;
  const sy = video.videoHeight / canvas.height;

  const box = [
    Math.round(selection.x * sx),
    Math.round(selection.y * sy),
    Math.round((selection.x + selection.width) * sx),
    Math.round((selection.y + selection.height) * sy)
  ];

  const form = new FormData();
  form.append("video", file);
  form.append("box", JSON.stringify(box));
  form.append("frame_index", String(
    Math.round(video.currentTime * 25)
  ));

  processButton.disabled = true;
  download.hidden = true;
  status.textContent = "Sending video to AI backend...";

  try {
    const response = await fetch(backend + "/api/process", {
      method: "POST",
      body: form
    });

    const result = await response.json();

    if (!response.ok || !result.success) {
      throw new Error(result.error || "Processing failed.");
    }

    download.href = result.download_url;
    download.download = "object-removed.mp4";
    download.hidden = false;

    status.textContent = "Video processing completed.";
  } catch (error) {
    status.textContent = "Error: " + error.message;
  } finally {
    processButton.disabled = false;
  }
};
