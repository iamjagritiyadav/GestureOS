
<div align="center">

# GestureOS

### AI-Powered Touchless Human–Computer Interaction

*Transforming hand gestures into intelligent digital interactions through real-time computer vision.*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge)
![LiteRT](https://img.shields.io/badge/LiteRT-4285F4?style=for-the-badge)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)

![Domain](https://img.shields.io/badge/Domain-Computer%20Vision-green)
![Accuracy](https://img.shields.io/badge/Accuracy-96.92%25-blue)
![Deployment](https://img.shields.io/badge/Deployment-Live-success)
![Status](https://img.shields.io/badge/Status-MVP%20Deployed-success)

**Developed by Jagriti Yadav**

[Live Demo](https://gesture-os-five.vercel.app/) •
[Desktop Application](GestureOS_MVP.zip) •
[Architecture](#3-system-architecture) •
[Model Performance](#4-model-performance)

</div>

---

## 1. Overview

GestureOS is an AI-powered human–computer interaction platform that translates hand gestures into digital commands using real-time computer vision.

The platform integrates a fine-tuned **MobileNetV3Small** neural network with MediaPipe hand tracking, landmark-based motion analysis and an intelligent gesture controller.

GestureOS explores practical applications of touchless navigation, presentation control and accessible computing through lightweight, privacy-preserving, on-device AI inference.

**Keywords:** Computer Vision, Human–Computer Interaction, Edge AI, Deep Learning, Transfer Learning, Gesture Recognition.

---

## 2. Core Capabilities

| Module | Functionality |
|---|---|
| Gesture Recognition | Real-time classification of eight hand gestures |
| Hand Tracking | 21-point hand landmark detection |
| Virtual Cursor | Gesture-based cursor navigation and selection |
| Scroll Interaction | Touchless navigation within the browser |
| Presentation Control | Gesture-based slide navigation |
| Desktop Interface | Windows application with experimental native input integration |
| Model Analytics | Real-time confidence scores and performance visualization |
| Edge AI | Local inference without cloud-based image processing |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Webcam / Image Input"] --> B["MediaPipe Hand Tracking"]
    B --> C["Image Preprocessing"]
    C --> D["MobileNetV3Small"]
    D --> E["Gesture Classification"]
    B --> F["Landmark Geometry"]
    E --> G["Intelligent Gesture Controller"]
    F --> G
    G --> H["Browser Interaction"]
    G --> I["Desktop Interface"]

    style A fill:#F1F5F9,stroke:#64748B,color:#334155
    style B fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    style C fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    style D fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95
    style E fill:#FEF3C7,stroke:#D97706,color:#78350F
    style F fill:#FEF3C7,stroke:#D97706,color:#78350F
    style G fill:#DCFCE7,stroke:#16A34A,color:#14532D
    style H fill:#D1FAE5,stroke:#059669,color:#064E3B
    style I fill:#D1FAE5,stroke:#059669,color:#064E3B
```

---

## 4. Model Performance

The model was trained using transfer learning and fine-tuning on the [HaGRID Sample 30K 384p dataset](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p).

| Dataset Metric | Value |
|---|---:|
| Valid Hand Annotations | 19,452 |
| Unique Images | 16,565 |
| Unique Subjects | 5,231 |
| Training Samples | 13,846 |
| Validation Samples | 2,680 |
| Testing Samples | 2,926 |
| Unseen Test Subjects | 785 |
| Subject Leakage | 0 |

### Model Evaluation

| Evaluation Metric | Keras Model | Optimized TFLite |
|---|---:|---:|
| Test Accuracy | **96.92%** | **96.65%** |
| Macro F1-Score | 96.69% | 96.31% |
| Model Size | 10.44 MB | 1.16 MB |
| Mean CPU Inference | — | 4.41 ms |

The optimized model achieves approximately **89% model-size reduction** with minimal loss in classification accuracy.

*Performance metrics are measured on the held-out Kaggle test dataset.*

[Training Notebook](research/training.ipynb) •
[Evaluation Results](research/deployment_metrics.json) •
[Optimized Model](assets/gesture_model.tflite)

---

## 5. Gesture Interaction

| Gesture | Browser Action |
|---|---|
| ✋ Palm | Activate Gesture Controller |
| ☝️ Index Finger | Virtual Cursor Movement |
| 🤏 Pinch | Select an Item |
| ✌️ Two Up | Scroll |
| 👍 Like | Next Slide |
| 👎 Dislike | Previous Slide |
| ✊ Fist / Stop | Deactivate Controls |

---

## 6. Technology Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,tensorflow,opencv,js,html,css,github,vercel&perline=8" alt="Technology Stack"/>

</div>

| Technology | Application |
|---|---|
| TensorFlow / Keras | Model training and fine-tuning |
| MobileNetV3Small | Lightweight image classification |
| MediaPipe | Hand detection and landmark tracking |
| OpenCV | Real-time image processing |
| LiteRT | Optimized edge inference |
| PySide6 | Desktop interface |
| JavaScript / LiteRT.js | Client-side AI inference |
| Vercel | Web application deployment |

---

## 7. Application Interface

<div align="center">

<img src="docs/control-center.png" alt="GestureOS Control Center" width="800"/>

</div>

### Web Application

A browser-based computer vision application featuring live camera recognition, image classification, confidence visualization and an interactive gesture-control environment.

### Desktop Application

A native Python-based desktop interface integrating real-time hand tracking, configurable gesture profiles and an experimental Windows input controller.

---

## 8. Deployment

| Platform | Implementation |
|---|---|
| Web Application | Vercel |
| Desktop Application | Windows / PySide6 |
| Inference Engine | LiteRT |
| Model Training | Kaggle GPU |
| Model Architecture | MobileNetV3Small |

### Live Application

**[Launch GestureOS](https://gesture-os-five.vercel.app/)**

### Desktop Installation

```powershell
py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe run.py
```

---

<div align="center">

### Developed by Jagriti Yadav

*Advancing human–computer interaction through intelligent, accessible and privacy-preserving computer vision.*

</div>

