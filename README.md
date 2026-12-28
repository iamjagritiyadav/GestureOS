# GestureOS

**Touchless PC control with on-device computer vision**  
Built by Jagriti Yadav · Windows desktop MVP

GestureOS turns hand poses into intentional desktop commands. Unlike a recognition-only demo, it combines a fine-tuned, lightweight image classifier with hand landmarks, a safety state machine and native Windows input. The target use cases are hands-free presentation navigation, media controls and basic cursor interaction. It is a prototype, not a certified accessibility device.

## Quick start (Windows 10/11, 64-bit)

1. Extract the entire project into a normal folder (e.g. Documents\GestureOS), not System32.
2. Install [Python 3.12 (64-bit)](https://www.python.org/downloads/) with the Python launcher enabled. No administrator privileges are required for GestureOS.
3. Double-click **setup_windows.bat**. Internet access is required for first-time Python dependency installation. Wait for the model/tracker verification and “Setup complete”.
4. Double-click **run_windows.bat**. The real trained classifier and the MediaPipe model are already included; no Kaggle account, training or model download is required at runtime.
5. Start camera, allow webcam access in Windows if needed, and hold one hand in view. Check that the predicted pose and confidence agree with your gesture.
6. Keep **Enable actual Windows input** unchecked initially. Press **Arm controls**, hold an open palm until ACTIVE, then use the gestures below. Check Last actions in preview.
7. Once preview is reliable, stop controls, check **Enable actual Windows input**, arm again and confirm. Test in a harmless application or a blank presentation.
8. Stop immediately with the Emergency stop button, fist, stop gesture, Ctrl+Shift+Q, or physical mouse at the top-left screen corner. Re-arm manually.

If the camera does not open, close other camera applications and try another camera index under Settings. If setup fails, copy the exact error in the terminal. For a reproducible local verification:
```powershell
.venv\Scripts\python.exe scripts\verify_install.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

![Control center — camera off](docs/control-center.png)

## Default gestures

Arm manually, then hold a **palm** for activation. **Fist** or **stop** disarms in every profile. Discrete commands are deliberately separated by a hold and cooldown; after a discrete command, relax the hand to neutral before repeating. Losing single-hand tracking disarms.

| Gesture | Desktop | Presentation | Media |
|---|---|---|---|
| One (index) | Cursor mode | — | Volume up |
| Two up | Scroll mode | Swipe mode | Volume down |
| Like | — | Next slide | Play / pause |
| Dislike | — | Previous slide | Mute |
| Palm | Activate when ready | Activate when ready | Activate when ready |
| Fist / stop | Emergency disarm | Emergency disarm | Emergency disarm |
| No gesture | No discrete action | No discrete action | No discrete action |

In cursor mode, point with the extended index finger. Brief thumb–index pinch then release = left click; sustained pinch = drag; thumb–middle pinch then release = right click. In scroll mode, move the two raised fingers up/down. In presentation swipe mode, move the two-up hand laterally; the foreground app receives arrow keys. Mapping and timing can be adjusted in the app without editing code.

## Pipeline

```text
Webcam frame (RGB)
    -> MediaPipe Hand Landmarker (21 landmarks; single-hand gate)
    -> padded hand crop (15% each side), 224 × 224, RGB float32 [0,255]
    -> MobileNetV3Small classifier (LiteRT / TFLite; normalization built in)
    -> class + probability, landmark geometry
    -> confidence / stability / cooldown / explicit arming state machine
    -> preview events OR allowlisted Windows mouse and keyboard commands
```

MediaPipe provides localization and motion geometry; the user-trained classifier provides the eight gesture scores. The classifier is not replaced by MediaPipe's gesture recognition. All processing runs on-device. Camera frames are not saved or uploaded.

## Model and evaluation

HaGRID Sample 30K 384p; 19,452 valid hand annotations in 16,565 images from 5,231 subjects. The train/validation/test split is subject-disjoint (13,846 / 2,680 / 2,926 hand annotations; 3,661 / 785 / 785 subjects).

| Metric | Keras | Optimized TFLite |
|---|---:|---:|
| Held-out test accuracy | 96.92% | 96.65% |
| Macro F1 | 96.69% | 96.31% |
| Model size | 10.44 MiB | 1.16 MiB |
| Kaggle CPU mean model latency | — | 4.41 ms |

These are exported Kaggle evaluation metrics on annotated hand crops, not measurements on this desktop pipeline. The runtime threshold of 98% is a conservative starting point selected from Keras validation (84.22% coverage, 99.51% accepted accuracy, 0.22% reported false activation). Those validation numbers do not prove a live false-command rate. Hand crops from MediaPipe landmarks can differ from training annotations. Real webcam and device-wise testing remain necessary.

## Project structure

```text
GestureOS/
  run.py                  Desktop entry point
  setup_windows.bat       Install and verify dependencies
  run_windows.bat         Start desktop UI
  build_windows.bat       Optional PyInstaller Windows folder build
  gestureos/
    model.py              Export contract and LiteRT inference
    camera.py             Webcam worker and MediaPipe tracker
    controller.py         Pure safety and gesture policy
    desktop.py            Native Windows input adapter
    ui.py                 PySide6 desktop dashboard
    settings.py           Local settings
  assets/                 Original TFLite weights, label/config and hand tracker
  research/               Keras weights, Kaggle notebook and evaluation evidence
  tests/                  Model and command-policy tests
  scripts/                Installation smoke test
  docs/                   Screenshot and live acceptance checklist
```

The notebook is a project copy of the supplied Kaggle notebook. Two missing code cells (annotation table construction and confusion-matrix generation) were restored for reproducibility; they have not been rerun. Existing notebook outputs and supplied evaluation files are retained. Intermediate training checkpoints are not bundled.

## Safety, privacy and limits

- Starts disarmed, with actual input disabled at every launch. No privileged operations, shell execution, text injection, camera recordings or cloud uploads.
- Fist/stop override at 85%, normal commands at 98%, hold at least 0.5 s and cooldown at least 0.8 s.
- Single-hand tracking, camera freshness and watchdog guard against stale input. Profile changes, tracking loss and manual emergency stop release the mouse and disarm.
- Cursor maps to the primary screen only. Native input goes to the currently active app and may be blocked by elevated windows. Gesture movement, confidence, lighting, occlusion, and camera positioning affect usability.
- Continuous pointer/pinch geometry is separate from discrete classification. The system is not guaranteed to recognize every stop pose. In case of application or OS crash, use physical controls to recover; the watchdog only runs while the app is responsive.
- Windows webcam, actual Windows input and frozen executable are unverified in the development environment. See [acceptance checklist](docs/TEST_PLAN.md).

To create a distributable executable after local testing, run **build_windows.bat** on Windows. Keep the resulting entire `dist\GestureOS\` folder together. This script is provided but its Windows output has not yet been tested.

## Sources and third-party assets

- Original project: https://github.com/iamjagritiyadav/hand-gesture-recognition-cnn
- HaGRID research dataset: https://github.com/hukenovs/hagrid ; training sample: https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p
- MediaPipe Hand Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- Bundled official float16 hand tracker: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
- LiteRT: https://ai.google.dev/edge/litert
- Python GUI: PySide6 (Qt) and OpenCV. Dependencies and external model retain their respective terms; review third-party licenses before public redistribution.
