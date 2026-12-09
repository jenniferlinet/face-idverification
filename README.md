---
title: Face ID Verification
emoji: 🪪
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Face + ID Verification System

An AI-powered identity verification system that combines real-time liveness detection, face registration, and ID card cross-verification using deep learning.

---

## Live deployment (free)

**Recommended host: [Hugging Face Spaces](https://huggingface.co/spaces)** — free CPU tier (~16 GB RAM), which is enough for DeepFace + MediaPipe. Platforms like Render’s free tier (512 MB) usually crash this stack.

### Deploy in ~5 minutes

1. Create a free account at [huggingface.co/join](https://huggingface.co/join)
2. Create a Space: [huggingface.co/new-space](https://huggingface.co/new-space)
   - **Space name:** `face-idverification` (or any name)
   - **SDK:** Docker
   - **Hardware:** CPU basic (free)
   - **Visibility:** Public
3. Create an access token with **Write** permission: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. From this repo, push to your Space:

```bash
# replace YOUR_HF_USERNAME with your Hugging Face username
git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/face-idverification
git push space main
# when prompted for password, paste your HF access token
```

5. Open your Space page. After the Docker build finishes (often 10–20 minutes the first time), use the app at:

`https://YOUR_HF_USERNAME-face-idverification.hf.space`

Open that direct `.hf.space` URL (not only the iframe on the Space page) so the browser can request camera permission.

**First verification** may take a few minutes while Facenet models download into the container cache.

---

## How It Works

The system validates a user's identity through three sequential steps:

1. **Liveness Detection** — Confirms the user is a real person (not a photo or deepfake) by tracking head movements in real time.
2. **Face Registration** — Captures and stores a clear face image for future reference.
3. **Face + ID Verification** — Cross-verifies the user's live face against their ID card photo and previously registered face.

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend Framework | Flask |
| Real-time Communication | Flask-SocketIO |
| Face Detection | MediaPipe |
| Face Recognition | DeepFace (Facenet512) |
| Image Preprocessing | OpenCV |
| OCR | pytesseract |
| Frontend | HTML, CSS, JavaScript |
| Utilities | NumPy, Pillow, base64 |

---

## Features

### Liveness Detection (Anti-Spoofing)
Guides the user through sequential head movements via real-time webcam stream:
- Look straight → Turn left → Turn right → Look straight

Tracks the nose tip x-coordinate from MediaPipe keypoints to detect genuine motion (not a static image or video replay).

### Face Registration
After liveness is confirmed, the backend captures and saves a face image. Image clarity is validated using **Laplacian variance** — blurry frames (below threshold `40.0`) are automatically rejected.

### ID Card Verification
The user uploads a live selfie and an ID card photo. The system:
- Applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to enhance low-contrast ID photos
- Uses **DeepFace** to compare:
  - Live photo vs. ID card photo
  - Live photo vs. registered face

Both comparisons must pass for verification to succeed.

### OCR (Optional / Extendable)
`pytesseract` is integrated for future use — such as extracting the name or ID number from the card to add text-based verification.

---

## Project Structure

```
├── app.py                  # Main Flask + SocketIO server
├── requirements.txt        # Python dependencies
├── Dockerfile              # Hugging Face Spaces / Docker deploy
├── registrations/          # Stored face registration images
└── templates/
    ├── register.html       # Liveness detection + face capture UI
    └── verify.html         # ID upload + verification UI
```

---

## Getting Started (local)

### Prerequisites
- Python 3.8+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed (for OCR support)
- Webcam access

### Installation

**1. Create and activate a virtual environment**
```bash
python -m venv venv2
# Windows
venv2\Scripts\activate
# macOS / Linux
source venv2/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. (Windows only) Set Tesseract path** in `app.py` if needed:
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

**4. Run the server**
```bash
FLASK_DEBUG=1 PORT=5000 python app.py
```

**5. Open in your browser**

| Page | URL |
|---|---|
| Registration | http://127.0.0.1:5000/ |
| Verification | http://127.0.0.1:5000/verify-page |

---

## Usage

### Step 1 — Register
- Go to the registration page.
- Allow webcam access.
- Follow the on-screen head movement instructions.
- Your face is captured and saved on liveness confirmation.

### Step 2 — Verify
- Go to the verification page.
- Upload a **live selfie** and your **ID card photo**.
- The system compares both images against your registered face.
- Result is displayed as a success or failure with a reason.

---

## Key Concepts

**Face Embedding** — A 512-dimensional vector encoding unique facial features, generated by the Facenet512 model.

**Cosine Similarity** — Used to measure the distance between two face embeddings. A smaller distance means a closer match.

**CLAHE** — Contrast Limited Adaptive Histogram Equalization; improves visibility in poor-quality or uneven-lighting ID photos.

**Laplacian Variance** — A blur detection metric. Low variance = blurry image = rejected capture.

**SocketIO** — Enables bidirectional real-time communication for live video frame streaming between browser and server.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Registration page |
| `GET` | `/verify-page` | Verification page |
| `WebSocket` | `/video_frame` | Receives webcam frames for liveness detection |
| `POST` | `/verify-with-id` | Accepts live image + ID card; returns verification result |

---

## Notes

- DeepFace runs in the container — face images are not sent to third-party face APIs.
- Registered face images are stored in the `registrations/` directory (ephemeral on free hosts; wiped on rebuild/restart).
- The liveness check uses relative nose movement, not absolute pixel values, making it resolution-independent.
- Free Spaces sleep when idle; the first request after sleep can be slow while the container wakes and models load.
