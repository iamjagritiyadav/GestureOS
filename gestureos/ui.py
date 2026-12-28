"""Qt desktop UI. The camera thread never injects OS input."""
import csv
import json
import time
from collections import deque
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont, QAction
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
    QGridLayout,QLabel,QPushButton,QCheckBox,QComboBox,QSlider,QSpinBox,QDoubleSpinBox,
    QFrame,QStackedWidget,QProgressBar,QListWidget,QScrollArea,QSizePolicy,QMessageBox)
from .controller import Controller, PROFILES, ACTIONS
from .camera import Camera
from .desktop import Desktop
from .model import EXPECTED, load_contract
from .paths import RESEARCH
from .settings import load, save

STYLE="""
QWidget{background:#10141C;color:#E7EBF2;font-family:'Segoe UI';font-size:13px;}
QFrame#rail{background:#0C1017;border-right:1px solid #242B38;}
QFrame#card{background:#171E29;border:1px solid #2A3546;border-radius:14px;}
QFrame#card QLabel{background:transparent;}
QLabel#brand{font-size:25px;font-weight:800;color:#F6F8FC;}
QLabel#muted{color:#9DAABC;}
QLabel#heading{font-size:27px;font-weight:700;color:#F6F8FC;}
QLabel#section{font-size:16px;font-weight:700;color:#F6F8FC;}
QLabel#metric{font-size:22px;font-weight:700;color:#5DE4C7;}
QLabel#state{font-size:13px;font-weight:700;color:#EBC071;}
QLabel#preview{background:#090D12;border:1px solid #2A3546;border-radius:12px;color:#A0ABBC;font-size:16px;}
QPushButton{background:#222C3A;border:1px solid #354255;border-radius:8px;padding:10px 14px;font-weight:600;}
QPushButton:hover{background:#354358;} QPushButton:disabled{color:#697584;background:#19212B;border-color:#273241;}
QPushButton#primary{background:#5DE4C7;color:#10201C;border:none;} QPushButton#primary:hover{background:#87EED7;} QPushButton#primary:disabled{background:#19212B;color:#697584;}
QPushButton#danger{background:#48262E;color:#FFC5CB;border-color:#86434D;}
QPushButton#nav{text-align:left;background:transparent;border:none;padding:12px;color:#A7B3C5;}
QPushButton#nav:checked{background:#263B3C;color:#69E8CF;}
QComboBox,QSpinBox,QDoubleSpinBox{background:#111823;border:1px solid #364457;border-radius:7px;padding:7px;}
QComboBox QAbstractItemView{background:#1B2430;selection-background-color:#355452;}
QCheckBox{spacing:8px;padding:4px;} QCheckBox::indicator{width:17px;height:17px;border:1px solid #768596;border-radius:4px;background:#10141C;}
QCheckBox::indicator:checked{background:#5DE4C7;border:1px solid #5DE4C7;}
QProgressBar{background:#293342;border:0;border-radius:4px;height:8px;text-align:center;color:#C5D0DE;}
QProgressBar::chunk{background:#5DE4C7;border-radius:4px;}
QListWidget{background:#111720;border:1px solid #2A3546;border-radius:8px;padding:5px;}
QScrollArea{border:0;} QSlider::groove:horizontal{height:5px;background:#354255;border-radius:2px;}
QSlider::handle:horizontal{background:#5DE4C7;width:15px;margin:-5px 0;border-radius:7px;}
"""
def label(text="",kind=None,wrap=False):
    x=QLabel(text)
    if kind: x.setObjectName(kind)
    x.setWordWrap(wrap)
    return x
def card():
    w=QFrame(); w.setObjectName("card"); l=QVBoxLayout(w);l.setContentsMargins(18,16,18,16);l.setSpacing(12);return w,l
def action(text,kind=None):
    b=QPushButton(text)
    if kind: b.setObjectName(kind)
    return b
def metric(caption,value):
    w,l=card();l.addWidget(label(caption,"muted"));v=label(value,"metric",True);l.addWidget(v);return w,v
def page_layout():
    w=QWidget();l=QVBoxLayout(w);l.setContentsMargins(0,0,0,0);l.setSpacing(16);return w,l

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GestureOS | Touchless PC Control")
        self.resize(1240,810); self.setMinimumSize(990,670)
        self.ctrl=Controller(); self.camera_index=load(self.ctrl); self.desktop=Desktop()
        self.cam=None; self.last_frame=None; self.last_error=None;self.output_count=0
        self.events=deque(maxlen=100);self.output=False
        self.config,_=load_contract()
        root=QWidget(); self.setCentralWidget(root)
        outer=QHBoxLayout(root);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
        rail=QFrame();rail.setObjectName("rail");rail.setFixedWidth(212)
        side=QVBoxLayout(rail);side.setContentsMargins(18,28,18,20);side.setSpacing(12)
        side.addWidget(label("GESTURE OS","brand"));side.addWidget(label("Touchless desktop control","muted"))
        side.addSpacing(24)
        self.nav=[]
        for title in ["Control center","Gesture mapping","Model analytics","Settings"]:
            b=action(title,"nav");b.setCheckable(True);b.clicked.connect(lambda checked,idx=len(self.nav): self.navigate(idx));side.addWidget(b);self.nav.append(b)
        side.addStretch()
        side.addWidget(label("ON-DEVICE INFERENCE","muted"))
        side.addWidget(label("MobileNetV3 · LiteRT","section"))
        side.addWidget(label("Jagriti Yadav  /  v1.0 MVP","muted"))
        outer.addWidget(rail)
        body=QWidget();out=QVBoxLayout(body);out.setContentsMargins(26,22,26,22);out.setSpacing(15)
        header=QHBoxLayout();self.page_title=label("Control center","heading");header.addWidget(self.page_title);header.addStretch()
        self.state_label=label("● DISARMED","state");header.addWidget(self.state_label);out.addLayout(header)
        self.stack=QStackedWidget();out.addWidget(self.stack,1);outer.addWidget(body,1)
        self.stack.addWidget(self.build_control())
        for page in (self.build_mapping(),self.build_analytics(),self.build_settings()):
            area=QScrollArea();area.setWidgetResizable(True);area.setWidget(page);self.stack.addWidget(area)
        self.navigate(0)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(33)

    def navigate(self,idx):
        self.stack.setCurrentIndex(idx)
        self.page_title.setText(self.nav[idx].text())
        for i,b in enumerate(self.nav): b.setChecked(i==idx)

    def build_control(self):
        w,l=page_layout()
        top=QHBoxLayout()
        top.addWidget(label("Start with a preview. PC actions remain off until explicitly enabled.","muted",True),1)
        self.profile=QComboBox();self.profile.addItems(list(PROFILES))
        self.profile.currentTextChanged.connect(self.change_profile)
        top.addWidget(self.profile);l.addLayout(top)
        stats=QHBoxLayout()
        for title,initial,attr in [("Camera","OFF","camera_stat"),("Gesture","—","gesture_stat"),("Confidence","—","confidence_stat"),("Pipeline","—","fps_stat")]:
            c,v=metric(title,initial);setattr(self,attr,v);stats.addWidget(c)
        l.addLayout(stats)
        row=QHBoxLayout();row.setSpacing(16)
        cam,cl=card();cl.addWidget(label("Live camera","section"))
        self.preview=label("Camera off\nStart preview to see hand tracking","preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumSize(400,270)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Expanding)
        cl.addWidget(self.preview,1)
        self.cam_info=label("Camera frames stay on this device.","muted",True);cl.addWidget(self.cam_info)
        controls=QHBoxLayout()
        self.start=action("Start camera","primary");self.start.clicked.connect(self.start_camera)
        self.stop=action("Stop camera");self.stop.clicked.connect(self.stop_camera);self.stop.setEnabled(False)
        controls.addWidget(self.start);controls.addWidget(self.stop)
        cl.addLayout(controls);row.addWidget(cam,3)
        right,rl=card();rl.addWidget(label("Command controller","section"))
        self.mode=label("Idle","metric");rl.addWidget(self.mode)
        self.status=label("Start camera to begin.","muted",True);rl.addWidget(self.status)
        self.allow=QCheckBox("Enable actual Windows input");self.allow.setEnabled(self.desktop.windows)
        self.allow.toggled.connect(self.change_output);rl.addWidget(self.allow)
        self.arm=action("Arm controls","primary");self.arm.setEnabled(False);self.arm.clicked.connect(self.arm_controls)
        self.disarm=action("Emergency stop","danger");self.disarm.clicked.connect(lambda:self.pause("Manually stopped"))
        rl.addWidget(self.arm);rl.addWidget(self.disarm)
        rl.addWidget(label("Ctrl + Shift + Q  •  move physical mouse to top-left corner","muted",True))
        rl.addWidget(label("Last actions","section"))
        self.log=QListWidget();self.log.setMinimumHeight(98);rl.addWidget(self.log,1)
        row.addWidget(right,2);l.addLayout(row,1)
        bottom=QHBoxLayout();self.latency=label("Latency —","muted");self.count=label("0 commands","muted");self.count.setMinimumWidth(168);self.count.setAlignment(Qt.AlignmentFlag.AlignRight)
        bottom.addWidget(self.latency);bottom.addStretch();bottom.addWidget(self.count);l.addLayout(bottom)
        return w

    def build_mapping(self):
        w,l=page_layout();l.addWidget(label("Profiles separate gesture commands from continuous hand tracking.","muted",True))
        fixed,fl=card();fl.addWidget(label("Safety gestures","section"))
        for a,b in [("Palm","Activate only after pressing Arm controls"),("Fist / Stop","Disarm immediately; manual re-arm required"),("No gesture / low confidence","No discrete command"),("No hand / two hands / stale camera","Disarm and release held mouse button")]:
            r=QHBoxLayout();r.addWidget(label(a),1);r.addWidget(label(b,"muted",True),2);fl.addLayout(r)
        l.addWidget(fixed)
        cfg,ml=card();ml.addWidget(label("Customize command profiles","section"))
        for profile in PROFILES:
            ml.addWidget(label(profile,"section"))
            r=QHBoxLayout()
            for gesture in PROFILES[profile]:
                col=QVBoxLayout();col.addWidget(label(gesture.replace("_"," ").title(),"muted"))
                box=QComboBox();box.addItems([a.replace("_"," ").title() for a in ACTIONS])
                box.setCurrentIndex(ACTIONS.index(self.ctrl.mappings[profile][gesture]))
                box.currentIndexChanged.connect(lambda idx,p=profile,g=gesture:self.set_mapping(p,g,ACTIONS[idx]))
                col.addWidget(box);r.addLayout(col,1)
            ml.addLayout(r)
        l.addWidget(cfg)
        l.addWidget(label("Cursor mode: point with index finger; short thumb–index pinch = click, sustained pinch = drag, thumb–middle pinch = right click. Scroll mode: move two raised fingers vertically. Presentation swipe mode: hold two-up, then move laterally.","muted",True))
        l.addStretch();return w

    def build_analytics(self):
        w,l=page_layout()
        l.addWidget(label("Held-out annotated hand crops, not live webcam accuracy.","muted",True))
        data=json.loads((RESEARCH/"deployment_metrics.json").read_text())
        row=QHBoxLayout()
        for a,b in [("Test accuracy",f'{data["tflite_accuracy"]:.2%}'),("Macro F1",f'{data["tflite_macro_f1"]:.2%}'),("Model size",f'{data["tflite_size_mb"]:.2f} MiB'),("Kaggle CPU latency",f'{data["mean_latency_ms"]:.2f} ms')]:
            c,_=metric(a,b);row.addWidget(c)
        l.addLayout(row)
        a,al=card();al.addWidget(label("Live classification scores","section"))
        self.bars={}
        for name in EXPECTED:
            r=QHBoxLayout();tag=label(name.replace("_"," ").title());tag.setFixedWidth(100);r.addWidget(tag)
            bar=QProgressBar();bar.setRange(0,1000);bar.setValue(0);bar.setTextVisible(False);r.addWidget(bar,1)
            val=label("—","muted");val.setFixedWidth(58);r.addWidget(val);al.addLayout(r);self.bars[name]=(bar,val)
        l.addWidget(a,1)
        b,bl=card();bl.addWidget(label("Evaluation provenance","section"))
        bl.addWidget(label("2,926 test hand annotations · 785 unseen subjects · subject-disjoint split.\nOriginal Keras accuracy: 96.92%; optimized accuracy: 96.65%.\n98% confidence threshold chosen from Keras validation results; TFLite and webcam false activation require separate validation.","muted",True))
        l.addWidget(b)
        return w

    def build_settings(self):
        w,l=page_layout()
        c,cl=card();cl.addWidget(label("Input preferences","section"))
        r=QHBoxLayout();r.addWidget(label("Camera index (restart camera to apply)"),1)
        self.cam_spin=QSpinBox();self.cam_spin.setRange(0,10);self.cam_spin.setValue(self.camera_index);self.cam_spin.valueChanged.connect(self.persist);r.addWidget(self.cam_spin);cl.addLayout(r)
        r=QHBoxLayout();r.addWidget(label("Cursor responsiveness"),1)
        v=QSlider(Qt.Orientation.Horizontal);v.setRange(10,100);v.setValue(round(self.ctrl.sensitivity*100))
        v.valueChanged.connect(lambda i:self.change_setting("sensitivity",i/100));r.addWidget(v,1);cl.addLayout(r)
        for title,attr,minimum,maximum in [("Gesture hold time (seconds)","hold",.5,1.5),("Command cooldown (seconds)","cooldown",.8,3.)]:
            r=QHBoxLayout();r.addWidget(label(title),1)
            spin=QDoubleSpinBox();spin.setRange(minimum,maximum);spin.setSingleStep(.1);spin.setValue(getattr(self.ctrl,attr));spin.valueChanged.connect(lambda x,a=attr:self.change_setting(a,x));r.addWidget(spin);cl.addLayout(r)
        l.addWidget(c)
        s,sl=card();sl.addWidget(label("Protection defaults","section"))
        sl.addWidget(label("Discrete classification threshold: 98% (fixed for MVP).\nFist and stop are conservative safety overrides at 85%. Hold and cooldown can be increased, but not lowered below defaults.\nWindows input is never automatically enabled at startup. Camera loss, profile changes and emergency stops disarm controls.","muted",True))
        l.addWidget(s)
        o,ol=card();ol.addWidget(label("Local privacy","section"));ol.addWidget(label("No video recording, image uploads, cloud inference or keyboard logging. Only profile and setting preferences are saved locally.","muted",True));l.addWidget(o);l.addStretch();return w

    def persist(self,*_):
        try: save(self.ctrl,self.cam_spin.value())
        except OSError as exc: self.status.setText("Could not save settings: "+str(exc))
    def change_setting(self,attr,value):
        self.pause("Settings changed; re-arm required");setattr(self.ctrl,attr,value);self.persist()
    def set_mapping(self,profile,gesture,action_name):
        self.pause("Mapping changed; re-arm required");self.ctrl.mappings[profile][gesture]=action_name;self.persist()
    def change_profile(self,profile):
        self.apply(self.ctrl.set_profile(profile));self.desktop.release()
    def change_output(self,value):
        self.pause("Output changed; re-arm required");self.output=bool(value and self.desktop.windows)
    def start_camera(self):
        if self.cam and self.cam.running(): return
        self.pause("Camera loading; preview only"); self.last_frame=None;self.last_error=None
        self.cam=Camera(self.cam_spin.value())
        self.cam.start();self.start.setEnabled(False);self.stop.setEnabled(True)
    def stop_camera(self):
        self.pause("Camera stopped")
        if self.cam:self.cam.stop()
        self.arm.setEnabled(False)
    def arm_controls(self):
        if self.cam and self.last_frame and time.monotonic()-self.last_frame.observation.time<.35:
            if self.output:
                answer=QMessageBox.question(self,"Enable actual desktop control",
                    "GestureOS will send mouse and keyboard input to the active Windows application. Start in a harmless test window. Use Ctrl+Shift+Q or the top-left physical mouse corner to stop. Continue?",
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
                if answer!=QMessageBox.StandardButton.Yes:return
            self.apply(self.ctrl.arm(time.monotonic()))
    def pause(self,reason):
        self.apply(self.ctrl.disarm(reason));self.desktop.release()
    def log_event(self,text):
        self.log.insertItem(0,time.strftime("%H:%M:%S")+"  "+text)
        while self.log.count()>35:self.log.takeItem(self.log.count()-1)
    def apply(self,events):
        for event in events:
            if event[0]=="status":
                self.status.setText(event[1]);self.log_event(event[1]);continue
            if event[0]=="release":
                self.desktop.release()
            elif self.output:
                if self.desktop.emergency() or self.desktop.corner():
                    self.pause("Physical emergency stop");break
                try:self.desktop.execute(event)
                except Exception as exc:
                    self.desktop.release();self.pause("Output error: "+str(exc));break
            if event[0]!="move":
                self.output_count+=1
                self.log_event(("Windows: " if self.output else "Preview: ")+" ".join(map(str,event)))
        self.state_label.setText("● "+self.ctrl.state+("  |  WINDOWS" if self.output else "  |  PREVIEW"))
        self.mode.setText(self.ctrl.mode.title())
        self.count.setText(f"{self.output_count} command events")
    def tick(self):
        now=time.monotonic()
        if self.ctrl.state!="DISARMED" and (self.desktop.emergency() or (self.output and self.desktop.corner())):
            self.pause("Physical emergency stop")
        self.apply(self.ctrl.watchdog(now))
        if not self.cam:return
        frame,error,status=self.cam.snapshot()
        self.camera_stat.setText("LIVE" if status=="Camera live" and self.cam.running() else ("OFF" if not self.cam.running() else "WAIT"))
        self.cam_info.setText(status if not error else error)
        self.start.setEnabled(not self.cam.running());self.stop.setEnabled(self.cam.running())
        if error and self.last_error!=error:
            self.last_error=error;self.pause("Camera error: "+error)
        fresh=frame is not None and now-frame.observation.time<.35 and self.cam.running() and not self.cam.stop_event.is_set()
        self.arm.setEnabled(bool(fresh and frame.observation.hand_count==1 and self.ctrl.state=="DISARMED"))
        if not fresh:
            self.preview.clear();self.preview.setText("Camera not ready" if self.cam.running() else "Camera off")
            self.gesture_stat.setText("—");self.confidence_stat.setText("—");self.fps_stat.setText("—");self.latency.setText("Latency —")
            for bar,val in self.bars.values():bar.setValue(0);val.setText("—")
            return
        if frame is self.last_frame:return
        self.last_frame=frame;o=frame.observation
        rgb=frame.rgb;h,w=rgb.shape[:2]
        img=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(img).scaled(self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        self.gesture_stat.setText(o.label.replace("_"," ").title())
        self.confidence_stat.setText(f"{o.confidence:.1%}" if frame.scores is not None else "—")
        self.fps_stat.setText(f"{frame.fps:.1f} FPS");self.latency.setText(f"Live pipeline {frame.latency_ms:.1f} ms")
        for i,name in enumerate(EXPECTED):
            bar,val=self.bars[name]
            score=float(frame.scores[i]) if frame.scores is not None else 0
            bar.setValue(round(score*1000));val.setText(f"{score:.1%}" if frame.scores is not None else "—")
        self.apply(self.ctrl.update(o,now))
    def closeEvent(self,event):
        self.pause("Application closing")
        if self.cam:self.cam.stop()
        self.desktop.release();event.accept()

def main():
    app=QApplication([]);app.setStyle("Fusion");app.setStyleSheet(STYLE)
    win=MainWindow();win.show();app.aboutToQuit.connect(win.desktop.release)
    return app.exec()
