"""Persist only user-selected UI and command preferences; never camera frames."""
import json
from .paths import USER_DIR
from .controller import PROFILES, ACTIONS

def load(controller):
    try:
        d=json.loads((USER_DIR/"settings.json").read_text())
        controller.sensitivity=min(1,max(.1,float(d.get("sensitivity",.65))))
        controller.hold=min(1.5,max(.5,float(d.get("hold",.5))))
        controller.cooldown=min(3,max(.8,float(d.get("cooldown",.8))))
        for profile,mapping in d.get("mappings",{}).items():
            if profile in PROFILES:
                for gesture,action in mapping.items():
                    if gesture in PROFILES[profile] and action in ACTIONS:
                        controller.mappings[profile][gesture]=action
        return min(10,max(0,int(d.get("camera",0))))
    except (OSError,ValueError,TypeError,AttributeError):
        return 0

def save(controller,camera):
    USER_DIR.mkdir(parents=True,exist_ok=True)
    p=USER_DIR/"settings.json"; tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"sensitivity":controller.sensitivity,"hold":controller.hold,
        "cooldown":controller.cooldown,"camera":camera,"mappings":controller.mappings},indent=2))
    tmp.replace(p)
