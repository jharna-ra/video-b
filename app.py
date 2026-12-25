import os, uuid, subprocess, shutil
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 700 * 1024 * 1024
ALLOWED_VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
ALLOWED_IMAGE = {".png", ".jpg", ".jpeg", ".webp"}
_model = None

def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO("yolov8n-seg.pt")
    return _model

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/api/upload")
def upload():
    video = request.files.get("video")
    banner = request.files.get("banner")
    if not video or not banner:
        return jsonify(error="Choose both a video and a replacement banner."), 400
    ve = Path(secure_filename(video.filename)).suffix.lower()
    ie = Path(secure_filename(banner.filename)).suffix.lower()
    if ve not in ALLOWED_VIDEO or ie not in ALLOWED_IMAGE:
        return jsonify(error="Use an MP4/MOV video and PNG/JPG banner."), 400
    job = uuid.uuid4().hex
    video.save(UPLOADS / (job + ve))
    banner.save(UPLOADS / (job + ie))
    return jsonify(job=job)

@app.get("/outputs/<path:name>")
def outputs(name):
    return send_from_directory(OUTPUTS, name, as_attachment=True)

def find_files(job):
    files = list(UPLOADS.glob(job + ".*"))
    video = next((p for p in files if p.suffix.lower() in ALLOWED_VIDEO), None)
    banner = next((p for p in files if p.suffix.lower() in ALLOWED_IMAGE), None)
    return video, banner

def order_quad(quad):
    pts = np.asarray(quad, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("Select four placement corners.")
    return pts

def make_ring_mask(shape, quad):
    h, w = shape
    poly = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(poly, np.int32(quad), 255)
    # Track the surface immediately around the placed banner, not the banner itself.
    k = max(15, int(min(h, w) * 0.035) | 1)
    expanded = cv2.dilate(poly, np.ones((k, k), np.uint8), iterations=1)
    return cv2.subtract(expanded, poly)

def track_quad(prev_gray, gray, prev_quad, points):
    if points is None or len(points) < 8:
        mask = make_ring_mask(prev_gray.shape, prev_quad)
        points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=500, qualityLevel=0.01,
                                         minDistance=5, mask=mask, blockSize=7)
    if points is None or len(points) < 8:
        return prev_quad, None, False
    nxt, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None,
                                             winSize=(31,31), maxLevel=3,
                                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if nxt is None or st is None:
        return prev_quad, None, False
    good_old = points[st.flatten() == 1].reshape(-1, 2)
    good_new = nxt[st.flatten() == 1].reshape(-1, 2)
    if len(good_old) < 8:
        return prev_quad, None, False
    H, inliers = cv2.findHomography(good_old, good_new, cv2.RANSAC, 4.0)
    if H is None or inliers is None or int(inliers.sum()) < 6:
        return prev_quad, None, False
    new_quad = cv2.perspectiveTransform(prev_quad.reshape(1,4,2), H).reshape(4,2)
    h, w = gray.shape
    if not np.isfinite(new_quad).all() or np.any(new_quad[:,0] < -w) or np.any(new_quad[:,0] > 2*w) or np.any(new_quad[:,1] < -h) or np.any(new_quad[:,1] > 2*h):
        return prev_quad, None, False
    # Keep inlier points for the next optical-flow step.
    inlier_mask = inliers.flatten().astype(bool)
    return new_quad.astype(np.float32), good_new[inlier_mask].reshape(-1,1,2), True

def foreground_alpha(frame, model, conf=0.35, key_color=None, key_tolerance=42, key_softness=24):
    """Create an AI foreground matte and optionally refine it with a sampled chroma key.

    The segmentation model detects COCO objects (people, vehicles, animals, etc.).
    A manually sampled colour is then removed from that matte. This is a refinement
    tool, not a guarantee of perfect keying on arbitrary textured backgrounds.
    """
    h, w = frame.shape[:2]
    result = model.predict(
        frame, conf=conf, verbose=False, imgsz=960, retina_masks=True
    )[0]
    foreground = np.zeros((h, w), dtype=np.uint8)
    if result.masks is not None and result.masks.data is not None:
        for mask in result.masks.data.cpu().numpy():
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            foreground = np.maximum(foreground, (mask > 0.30).astype(np.uint8) * 255)
    if not np.any(foreground):
        return np.zeros((h, w), dtype=np.float32)

    k = max(5, min(21, (int(min(h, w) * 0.008) | 1)))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    foreground = cv2.dilate(foreground, np.ones((k, k), np.uint8), iterations=1)
    alpha = cv2.GaussianBlur(foreground.astype(np.float32) / 255.0, (0, 0), 1.2)

    # Manual chroma-key refinement: sampled colour becomes transparent inside
    # the AI matte. RGB values arrive from the browser; OpenCV frames are BGR.
    if key_color is not None and len(key_color) == 3:
        key_rgb = np.asarray(key_color, dtype=np.float32)
        key_bgr = key_rgb[::-1]
        dist = np.sqrt(np.sum((frame.astype(np.float32) - key_bgr[None, None, :]) ** 2, axis=2))
        inner = float(max(0, key_tolerance))
        outer = inner + float(max(1, key_softness))
        keep = np.clip((dist - inner) / (outer - inner), 0.0, 1.0)
        keep = keep * keep * (3.0 - 2.0 * keep)  # smoothstep
        alpha *= keep.astype(np.float32)
    return np.clip(alpha, 0.0, 1.0)

def composite_frame(frame, banner, quad, model, conf, key_color=None, key_tolerance=42, key_softness=24):
    """Composite original background, tracked banner, then AI-keyed foreground."""
    h, w = frame.shape[:2]
    bh, bw = banner.shape[:2]
    src = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
    H = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    warped_banner = cv2.warpPerspective(banner, H, (w, h), flags=cv2.INTER_LINEAR)

    background_layer = frame.astype(np.float32).copy()
    banner_region = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(banner_region, np.int32(quad), 255)
    banner_alpha = banner_region.astype(np.float32) / 255.0
    banner_layer = (
        warped_banner.astype(np.float32) * banner_alpha[..., None]
        + background_layer * (1.0 - banner_alpha[..., None])
    )

    foreground_alpha_map = foreground_alpha(
        frame, model, conf, key_color=key_color,
        key_tolerance=key_tolerance, key_softness=key_softness
    )
    final = (
        frame.astype(np.float32) * foreground_alpha_map[..., None]
        + banner_layer * (1.0 - foreground_alpha_map[..., None])
    )
    return np.clip(final, 0, 255).astype(np.uint8)

@app.post("/api/process")
def process():
    data = request.get_json(force=True)
    job = str(data.get("job", ""))
    try:
        quad = order_quad(data.get("quad", []))
    except Exception as e:
        return jsonify(error=str(e)), 400
    conf = float(data.get("confidence", 0.35))
    key_color = data.get("key_color") if data.get("key_enabled") else None
    if key_color is not None:
        if not isinstance(key_color, list) or len(key_color) != 3 or not all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in key_color):
            return jsonify(error="Invalid sampled key colour."), 400
        key_color = [int(v) for v in key_color]
    key_tolerance = int(max(0, min(180, data.get("key_tolerance", 42))))
    key_softness = int(max(1, min(120, data.get("key_softness", 24))))
    video_path, banner_path = find_files(job)
    if not video_path or not banner_path:
        return jsonify(error="Uploaded files not found. Please upload again."), 404
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return jsonify(error="Could not open this video."), 400
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    banner = cv2.imread(str(banner_path), cv2.IMREAD_COLOR)
    if banner is None:
        cap.release(); return jsonify(error="Could not read the banner image."), 400
    # Read first frame; the selected quadrilateral is the banner's placement on this frame.
    ok, first = cap.read()
    if not ok:
        cap.release(); return jsonify(error="Could not read the first video frame."), 400
    out_name = job + "_banner_replaced.mp4"
    silent_path = OUTPUTS / (job + "_silent.mp4")
    final_path = OUTPUTS / out_name
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
    if not writer.isOpened():
        cap.release(); return jsonify(error="Could not create output video."), 500
    frames = 0; tracked = 0; lost = 0
    prev_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    current_quad = quad.copy()
    ring = make_ring_mask(prev_gray.shape, current_quad)
    points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=500, qualityLevel=0.01, minDistance=5, mask=ring, blockSize=7)
    try:
        model = get_model()
        frame = first
        while True:
            if frames > 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                next_quad, next_points, ok_track = track_quad(prev_gray, gray, current_quad, points)
                if ok_track:
                    current_quad = next_quad; points = next_points; tracked += 1
                else:
                    lost += 1
                    points = None
                processed = composite_frame(frame, banner, current_quad, model, conf, key_color, key_tolerance, key_softness)
                writer.write(processed)
                prev_gray = gray
            else:
                processed = composite_frame(frame, banner, current_quad, model, conf, key_color, key_tolerance, key_softness)
                writer.write(processed)
            frames += 1
            ok, frame = cap.read()
            if not ok: break
    except Exception as e:
        cap.release(); writer.release(); silent_path.unlink(missing_ok=True)
        return jsonify(error=f"AI processing failed: {e}"), 500
    cap.release(); writer.release()
    ffmpeg = shutil.which("ffmpeg")
    audio = "not included (install FFmpeg to preserve source audio)"
    if ffmpeg:
        cmd = [ffmpeg,"-y","-i",str(silent_path),"-i",str(video_path),"-map","0:v:0","-map","1:a?","-c:v","copy","-c:a","aac","-shortest",str(final_path)]
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if run.returncode == 0:
            silent_path.unlink(missing_ok=True); audio = "source audio preserved when present"
        else:
            os.replace(silent_path, final_path)
    else:
        os.replace(silent_path, final_path)
    return jsonify(output_url=f"/outputs/{out_name}", frames=frames, tracked_frames=tracked,
                   tracking_fallback_frames=lost, audio=audio,
                   note="Three-layer composite: original video background, tracked replacement banner, and AI-segmented foreground objects on top. Optional sampled-colour keying refines the AI matte. Segmentation can miss objects or fine edges; review the result.")

@app.post("/api/cleanup")
def cleanup():
    data = request.get_json(silent=True) or {}
    job = str(data.get("job", ""))
    if not job or len(job) != 32 or any(c not in "0123456789abcdef" for c in job):
        return jsonify(ok=True)
    for folder in (UPLOADS, OUTPUTS):
        for p in folder.glob(job + "*"):
            try: p.unlink()
            except OSError: pass
    return jsonify(ok=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
