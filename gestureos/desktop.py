"""Allowlisted Windows input. No shell commands, text injection or network."""
import sys
import ctypes

KEYS = {"next_slide":0x27, "previous_slide":0x25,
        "volume_up":0xAF, "volume_down":0xAE, "play_pause":0xB3,
        "mute":0xAD, "next_track":0xB0, "previous_track":0xB1,
        "escape":0x1B, "enter":0x0D}

class Desktop:
    def __init__(self):
        self.windows=sys.platform=="win32"
        self.u=ctypes.windll.user32 if self.windows else None
        self.pressed=False

    def emergency(self):
        if not self.windows: return False
        down=lambda key: bool(self.u.GetAsyncKeyState(key)&0x8000)
        # Physical global emergency chord. Polling doesn't capture typed text.
        return down(0x11) and down(0x10) and down(0x51)

    def corner(self):
        if not self.windows: return False
        from ctypes.wintypes import POINT
        pt=POINT()
        if not self.u.GetCursorPos(ctypes.byref(pt)): return False
        return pt.x<=1 and pt.y<=1

    def release(self):
        if self.windows and self.pressed:
            self.u.mouse_event(0x0004,0,0,0,0)
        self.pressed=False

    def execute(self, event):
        if not self.windows: raise RuntimeError("Windows output is not available")
        kind,*args=event
        if kind=="move":
            w,h=self.u.GetSystemMetrics(0),self.u.GetSystemMetrics(1)
            self.u.SetCursorPos(round(args[0]*(w-1)),round(args[1]*(h-1)))
        elif kind=="click":
            flags=(0x0002,0x0004) if args[0]=="left" else (0x0008,0x0010)
            self.u.mouse_event(flags[0],0,0,0,0)
            self.u.mouse_event(flags[1],0,0,0,0)
        elif kind=="press":
            if not self.pressed:
                self.u.mouse_event(0x0002,0,0,0,0); self.pressed=True
        elif kind=="release":
            self.release()
        elif kind=="scroll":
            self.u.mouse_event(0x0800,0,0,int(args[0])*120,0)
        elif kind=="command":
            key=KEYS[args[0]]
            self.u.keybd_event(key,0,0,0)
            self.u.keybd_event(key,0,2,0)
