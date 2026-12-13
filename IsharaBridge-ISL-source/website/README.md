# IsharaBridge ISL

A React + Vite + Tailwind CSS kiosk prototype for two-way public-service communication using Indian Sign Language.

## Run locally

Requirements:

- Node.js 18 or newer
- npm 9 or newer
- Python 3.9 or newer
- A modern browser such as Chrome or Edge
- Webcam access for live hand tracking

From the `ISL_Project` root, install the backend dependencies and start the recognizer:

```bash
pip install flask flask-cors opencv-python mediapipe==0.10.14 numpy scikit-learn joblib "protobuf<5"
python backend.py
```

In another terminal, install and start the website:

```bash
cd IsharaBridge-ISL-source/website
npm install
npm run dev
```

Open the URL printed by Vite, usually:

```text
http://localhost:3000
```

When the page opens, allow camera access. The live landmark preview runs in the browser; each recorded three-second clip is sent to the local Python recognizer. MediaPipe Tasks Vision downloads its WASM runtime and hand-landmarker model from the CDN the first time it starts, so internet access is required for the live landmark detector.

## Production build

```bash
npm run build
npm run preview
```

## What is included

- Automatic webcam permission request
- Live hand landmark overlay using MediaPipe Tasks Vision
- Trained-model sign recognition for seven supported signs
- Staff speech-to-text with browser SpeechRecognition
- Staff text plus visual ISL sign-sequence response cards
- English, Hindi, and Tamil output
- Quick phrases for hospital, bank, and government-office counters
- Emergency help, interpreter request, conversation timeline, and session clear
- High-contrast accessibility mode

## Important translation note

The trained recognizer supports seven isolated signs only; it is not a full ISL translator. The live hand-landmark overlay is a demo shortcut and does not provide sign recognition. Use the phrase cards as a fallback if the recognizer is offline.
