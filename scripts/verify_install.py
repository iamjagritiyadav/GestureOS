"""Test actual model and tracker initialization without opening camera."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
import mediapipe as mp
from PySide6.QtCore import qVersion
from gestureos.model import Classifier
from gestureos.camera import asset_path

model=Classifier()
points=tuple((.30+i%5*.08,.20+i//5*.10) for i in range(21))
_,_,probs,_=model.predict(np.zeros((480,640,3),np.uint8),points)
assert probs.shape==(8,)
opts=mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(asset_path())),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
with mp.tasks.vision.HandLandmarker.create_from_options(opts) as tracker:
    result=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
        data=np.zeros((480,640,3),np.uint8)),0)
    assert not result.hand_landmarks
print("LiteRT model, MediaPipe tracker, OpenCV and Qt OK.")
print("Qt:",qVersion(),"OpenCV:",cv2.__version__,"MediaPipe:",mp.__version__)
print("Smoke test only; real webcam and Windows input must be tested separately.")
