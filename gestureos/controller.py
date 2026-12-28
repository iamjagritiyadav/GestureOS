"""Pure, testable action policy. No OS calls happen in this module."""
from dataclasses import dataclass
from math import hypot, isfinite

PROFILES = {
    "Desktop": {"one":"cursor", "two_up":"scroll", "like":"none", "dislike":"none"},
    "Presentation": {"one":"none", "two_up":"swipe", "like":"next_slide", "dislike":"previous_slide"},
    "Media": {"one":"volume_up", "two_up":"volume_down", "like":"play_pause", "dislike":"mute"}
}
ACTIONS = ("none","cursor","scroll","swipe","next_slide","previous_slide",
           "volume_up","volume_down","play_pause","mute","next_track","previous_track","escape","enter")
@dataclass(frozen=True)
class Observation:
    time: float
    label: str
    confidence: float
    points: tuple = ()
    aspect: float = 1.0
    hand_count: int = 1

def dist(a,b,aspect):
    return hypot((a[0]-b[0])*aspect,a[1]-b[1])

class Controller:
    """Physical arm button → hold palm → active. Every pause requires manual rearm."""
    def __init__(self):
        self.profile="Desktop"
        self.mappings={k:dict(v) for k,v in PROFILES.items()}
        self.threshold=.98
        self.hold=.5
        self.cooldown=.8
        self.sensitivity=.65
        self.state="DISARMED"
        self.mode="idle"
        self.candidate=None
        self.since=0.
        self.fired=False
        self.last_command=-100.
        self.last_seen=-100.
        self.pinched=None
        self.pinch_since=0.
        self.dragging=False
        self.pointer=None
        self.scroll_y=None
        self.swipe_origin=None
        self.neutral_since=None
        self.command_latched=False
    def _clear_motion(self):
        actions=[("release",)] if self.dragging else []
        self.pinched=None; self.dragging=False; self.pointer=None
        self.scroll_y=None; self.swipe_origin=None
        return actions
    def disarm(self, reason="Paused"):
        actions=self._clear_motion()
        self.state="DISARMED"; self.mode="idle"
        self.candidate=None; self.fired=False; self.neutral_since=None; self.command_latched=False
        return actions+[("status",reason)]
    def arm(self, now):
        actions=self.disarm()
        self.state="READY"; self.last_seen=now; self.last_command=now-self.cooldown
        return actions+[("status","Hold an open palm to activate")]
    def set_profile(self, profile):
        if profile not in PROFILES:
            raise ValueError("Unknown profile")
        self.profile=profile
        return self.disarm("Profile changed; re-arm to use controls")
    def watchdog(self, now):
        if self.state!="DISARMED" and now-self.last_seen>.50:
            return self.disarm("Tracking lost; re-arm required")
        return []
    def _event(self, label, now):
        """One event per stable gesture. Require neutral/new gesture before repeating."""
        if label != self.candidate:
            self.candidate=label; self.since=now; self.fired=False
        if label is None or self.fired or now-self.since<self.hold:
            return False
        if now-self.last_command<self.cooldown and label not in ("stop","fist"):
            return False
        self.fired=True; self.last_command=now
        return True
    def update(self,o,now):
        if self.state=="DISARMED":
            return []
        if (not isfinite(o.time) or now-o.time>.35 or o.time>now+.05
                or o.hand_count!=1 or len(o.points)!=21 or not isfinite(o.aspect) or o.aspect<=0
                or any(not isfinite(v) for p in o.points for v in p)):
            return self.disarm("No fresh single-hand tracking; re-arm required")
        self.last_seen=o.time
        p=o.points
        label=o.label if isfinite(o.confidence) and o.confidence>=self.threshold else None
        # Conservative safety override: stop/fist at lower confidence, no hold.
        if o.label in ("stop","fist") and o.confidence>=.85:
            return self.disarm("Stopped by "+o.label)
        if self.state=="READY":
            if self._event("palm" if label=="palm" else None,o.time):
                self.state="ACTIVE"; self.mode="idle"
                return [("status","Active — choose a gesture")]
            return []
        actions=[]
        if label is None or label=="no_gesture":
            if self.neutral_since is None: self.neutral_since=o.time
            if o.time-self.neutral_since>=.30: self.command_latched=False
        else: self.neutral_since=None
        # Pinch is geometry-based; avoid classification mode switches during clicks/drags.
        scale=max(dist(p[0],p[9],o.aspect),.04)
        li=dist(p[4],p[8],o.aspect)/scale
        ri=dist(p[4],p[12],o.aspect)/scale
        if self.mode=="cursor":
            if self.pinched:
                value=li if self.pinched=="left" else ri
                if value>.34:
                    if self.dragging:
                        actions.append(("release",))
                    elif o.time-self.pinch_since>=.10:
                        actions.append(("click",self.pinched))
                    self.pinched=None; self.dragging=False
                elif self.pinched=="left" and not self.dragging and o.time-self.pinch_since>=.42:
                    self.dragging=True; actions.append(("press",))
            elif self.pointer is not None and min(li,ri)<.20 and abs(li-ri)>.07:
                self.pinched="left" if li<ri else "right"; self.pinch_since=o.time
                self.candidate=None; self.fired=False
        if not self.pinched and self._event(label,o.time):
            command=self.mappings[self.profile].get(label,"none")
            if command in ("cursor","scroll","swipe"):
                if self.mode!=command:
                    actions+=self._clear_motion(); self.mode=command
                    actions.append(("status",command.title()+" mode"))
            elif command!="none" and not self.command_latched:
                actions.append(("command",command)); self.command_latched=True
        # Continuous movement requires deliberate geometry / mode. An ordinary
        # hand pose cannot move the pointer unless index is extended.
        idx_extended=dist(p[8],p[0],o.aspect)>dist(p[6],p[0],o.aspect)*1.14
        if self.mode=="cursor" and (idx_extended or self.pinched):
            # Mirror horizontally for intuitive interaction; avoid screen corners.
            x=min(.98,max(.02,(1-p[8][0]-.12)/.76))
            y=min(.98,max(.02,(p[8][1]-.12)/.76))
            alpha=.12+.48*self.sensitivity
            self.pointer=(x,y) if self.pointer is None else tuple(a+alpha*(b-a) for a,b in zip(self.pointer,(x,y)))
            actions.append(("move",*self.pointer))
        elif self.mode=="cursor":
            self.pointer=None
        if self.mode=="scroll":
            # Only two-up classification enables continuous scrolling.
            if label=="two_up":
                y=(p[8][1]+p[12][1])/2
                if self.scroll_y is None: self.scroll_y=y
                delta=self.scroll_y-y
                if abs(delta)>.028:
                    actions.append(("scroll",1 if delta>0 else -1)); self.scroll_y=y
            else: self.scroll_y=None
        if self.mode=="swipe":
            if label=="two_up":
                x=1-p[9][0]
                if self.swipe_origin is None: self.swipe_origin=(x,o.time)
                ox,ot=self.swipe_origin
                if o.time-ot>1.2: self.swipe_origin=(x,o.time)
                elif abs(x-ox)>.23 and o.time-self.last_command>=self.cooldown:
                    actions.append(("command","next_slide" if x>ox else "previous_slide"))
                    self.last_command=o.time; self.swipe_origin=(x,o.time)
            else: self.swipe_origin=None
        return actions
