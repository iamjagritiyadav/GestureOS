# GestureOS Web — Vercel-ready browser demo

This update adds a static, browser-based companion to the existing Windows MVP.
It does not remove or replace the Python desktop source or original model.

## Deploy from GitHub

1. Extract the web update ZIP directly into the existing GestureOS repository root, alongside `run.py`, `assets/`, and `research/`.
2. Commit and push the new files (`web/`, `scripts/build-web.mjs`, `scripts/web-batch-offsets.json`, `package.json`, `package-lock.json`, `vercel.json`, and this document).
3. In the linked Vercel project, use Framework Preset **Other**, Root Directory **.** (repository root), Install Command **npm ci**, Build Command **npm run build**, Output Directory **web-dist**. The included `vercel.json` sets these deployment options.
4. Redeploy from the new Git commit. Do not redeploy the earlier desktop-only commit.
5. Open the HTTPS site in a recent Chrome or Edge browser, wait for **Model & tracker ready**, and start the camera or upload a photo.

No Python entry point, server, API keys, or camera uploads are required.

## Local build (optional)

With Node.js 22+ installed:

```sh
npm ci
npm run build
python -m http.server 8000 --directory web-dist
```

Then open http://localhost:8000. Camera access requires localhost or HTTPS.
Do not commit the generated `web-dist/` or `node_modules/`.

## What runs locally in the browser

MediaPipe Hand Landmarker finds the hand, and LiteRT.js (Wasm CPU) uses the original
trained MobileNetV3Small weights to classify a padded 224x224 RGB float32 hand crop.
The build verifies the exact original SHA-256 and creates a fixed-batch-one web copy
by changing only 110 dynamic shape-signature values (-1 to 1). No retraining, quantization,
operator or weight changes are made. Original desktop weights stay untouched.
The two copies produced identical probabilities on 10 synthetic numeric test inputs
in the Python LiteRT runtime (max difference 0). This is a compatibility check, not a
new dataset accuracy evaluation.

The browser demo has a virtual cursor/click sandbox, scrollable reading panel and
presentation controls. It cannot control your real Windows cursor, other tabs or apps.
Camera controls are opt-in. Image processing remains local; camera frames are not uploaded.
The browser sandbox uses a 90% classification threshold for selected commands and
geometry for cursor movement; it is deliberately separate from the Windows safety policy.

## Verified in development

- Static build success and source hash check.
- Genuine LiteRT.js inference and MediaPipe initialization in headless Chromium.
- MediaPipe test photo (thumb up): classified Like, confidence 90.8% in this smoke test.
- Simulated camera stream start/stop and no-hand handling.
- Manual presentation navigation and responsive mobile layout.
- A real webcam gesture-driven sandbox session on the user's laptop and Vercel production deploy still need verification. The first Windows native cursor/scroll test did not work.

## Third-party runtime

- LiteRT.js: https://developers.google.com/edge/litert/web/index
- MediaPipe Hand Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js
- HaGRID: https://github.com/hukenovs/hagrid
- Vercel project configuration: https://vercel.com/docs/project-configuration/vercel-json

The project packages are pinned by package-lock.json. The build stages model assets and
runtime JavaScript/WASM from those dependencies; respective upstream terms apply.
