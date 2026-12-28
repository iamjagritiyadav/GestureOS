"""Background camera and local inference; only the newest frame is retained."""
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from .paths import ASSETS, USER_DIR
from .controller import Observation
from .model import Classifier

CONNECTIONS=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
             (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
             (13,17),(17,18),(18,19),(19,20),(0,17))

def asset_path():
    bundled=ASSETS/"hand_landmarker.task"
    if bundled.is_file(): return bundled
    local=USER_DIR/"hand_landmarker.task"
    if local.is_file(): return local
    raise FileNotFoundError("Hand tracker asset not installed. Run setup_windows.bat first.")

@dataclass
class Frame:
    observation: Observation
    rgb: object
    scores: object
    fps: float
    latency_ms: float

class Camera:
    def __init__(self,index=0):
        self.index=index; self.stop_event=threading.Event()
        self.lock=threading.Lock(); self.latest=None; self.error=None
        self.thread=None; self.status="Camera stopped"

    def start(self):
        if self.thread and self.thread.is_alive(): return False
        self.stop_event.clear(); self.error=None; self.latest=None
        self.status="Loading local models…"
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start(); return True

    def stop(self): self.stop_event.set()
    def running(self): return bool(self.thread and self.thread.is_alive())
    def snapshot(self):
        with self.lock: return self.latest,self.error,self.status

    def _run(self):
        cap=None
        try:
            import cv2
            import mediapipe as mp
            import numpy as np
            model=Classifier()
            options=mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(asset_path())),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2, min_hand_detection_confidence=.55,
                min_hand_presence_confidence=.55, min_tracking_confidence=.55)
            if self.stop_event.is_set(): return
            cap=cv2.VideoCapture(self.index)
            if not cap.isOpened(): raise RuntimeError("Cannot open camera. Check Windows camera permission and camera index.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            prev=time.monotonic(); stamp=-1; fps=0.
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
                while not self.stop_event.is_set():
                    start=time.monotonic()
                    ok,bgr=cap.read()
                    if not ok or bgr is None: raise RuntimeError("Camera disconnected or frame unavailable")
                    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    h,w=rgb.shape[:2]
                    stamp=max(stamp+1,int(start*1000))
                    result=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),stamp)
                    hands=result.hand_landmarks
                    label="No hand"; confidence=0.; scores=None; points=()
                    # Never infer a command when two hands are visible.
                    if len(hands)==1:
                        points=tuple((float(p.x),float(p.y)) for p in hands[0])
                        try:
                            label,confidence,scores,bounds=model.predict(rgb,points)
                            x1,y1,x2,y2=bounds
                            cv2.rectangle(rgb,(round(x1*w),round(y1*h)),(round(x2*w),round(y2*h)),(56,220,189),2)
                        except ValueError:
                            label="Invalid hand crop"; points=()
                    elif len(hands)>1: label="Multiple hands"
                    for hand in hands:
                        coords=[(round(p.x*w),round(p.y*h)) for p in hand]
                        for i,j in CONNECTIONS: cv2.line(rgb,coords[i],coords[j],(56,220,189),2,cv2.LINE_AA)
                        for p in coords: cv2.circle(rgb,p,3,(240,249,250),-1,cv2.LINE_AA)
                    elapsed=(time.monotonic()-start)*1000
                    instant=1/max(time.monotonic()-prev,.001); prev=time.monotonic()
                    fps=instant if not fps else .85*fps+.15*instant
                    obs=Observation(start,label,confidence,points,w/h,len(hands))
                    frame=Frame(obs,np.ascontiguousarray(rgb[:,::-1]),scores,fps,elapsed)
                    with self.lock:
                        self.latest=frame; self.status="Camera live"
                    self.stop_event.wait(max(0,.025-(time.monotonic()-start)))
        except Exception as exc:
            with self.lock: self.error=str(exc); self.status="Camera error"; self.latest=None
        finally:
            if cap is not None: cap.release()
            with self.lock:
                if self.error is None: self.status="Camera stopped"
