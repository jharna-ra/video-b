BannerReplace AI — Local Studio (tracked placement prototype)

WINDOWS SETUP
1. Install Python 3.10–3.12 from https://www.python.org/downloads/ and enable “Add Python to PATH”.
2. Extract this ZIP into a normal folder.
3. Double-click START_WINDOWS.bat.
4. When the terminal says the server is running, open http://127.0.0.1:5000 in Chrome or Edge.

HOW TO USE
1. Upload the original video.
2. Upload the replacement banner image.
3. Pause on a clear frame where the banner should appear.
4. Click the four corners of the intended banner placement in this order: top-left, top-right, bottom-right, bottom-left.
5. Click Process with AI and wait for the output link.
6. Download and review the video.

WHAT THIS VERSION DOES
- Runs locally on your Windows laptop; video is not sent to a third-party AI service.
- Tracks the selected surface from frame to frame using OpenCV optical flow and homography estimation.
- Uses YOLO instance segmentation to detect people frame-by-frame, creates a soft foreground alpha matte, and composites them on a separate top layer above the replacement banner. The compositing order is: original video background → replacement banner → detected people.
- Exports MP4 and preserves source audio when FFmpeg is installed and available in PATH.
- Attempts to clear the current job's temporary files when the browser page is closed or refreshed.

IMPORTANT LIMITATIONS
- This is an experimental prototype, not a one-click generative AI editor.
- You must position the banner once by clicking four corners. After that, tracking is automatic.
- Tracking can drift with fast camera movement, motion blur, cuts, low-texture surfaces, or when the surrounding surface is fully hidden. Review the entire output.
- The foreground layer currently prioritizes people (YOLO COCO person class). Segmentation can miss partially hidden people, fine hair/clothing edges, motion-blurred limbs, or unusual poses. It is not perfect depth understanding; review the result, especially where people overlap the banner.
- The tool replaces pixels inside the selected quadrilateral. It does not reconstruct the original wall or scenery outside that area.
- Temporary uploads and output are stored locally while processing. Browser cleanup runs on page exit, but a crash or forced shutdown may leave files in uploads/outputs; delete those folders if needed.
- First run installs packages and downloads the YOLO segmentation model. CPU processing may be slow; a supported NVIDIA GPU may help.

AUDIO
For audio preservation, install FFmpeg from https://ffmpeg.org/download.html and ensure ffmpeg is available in PATH.


NEW: AI + MANUAL CHROMA KEY
- AI segmentation now runs across the model's recognised object classes, not only the person class. It can detect people, vehicles, animals and other COCO objects.
- Optional Manual Chroma Key: click “Pick colour from video”, then click a colour in the preview. The sampled colour is suppressed inside the AI foreground matte.
- Colour tolerance controls how much of the sampled colour is removed; edge softness feathers the transition.
- Clear key colour turns off the manual refinement while keeping AI segmentation enabled.

IMPORTANT LIMITATION
The manual colour picker refines the AI foreground mask; it is not a full independent green-screen keyer. It works best when the selected colour appears on the detected foreground subject or as colour spill. On ordinary complex scenes, AI segmentation remains the main separation method. Review the rendered result for edge errors and missed objects.
