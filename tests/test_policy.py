import unittest
from gestureos.controller import Controller, Observation

# Synthetic landmark inputs exercise policy only; never claim model accuracy.
P=tuple((.35+(i%5)*.045,.35+(i//5)*.04) for i in range(21))
def obs(t,label="palm",score=.99,points=P,count=1):
    return Observation(t,label,score,points,1.0,count)
def activate(c,t=1.):
    c.arm(t);c.update(obs(t),t);c.update(obs(t+.55),t+.55)
    assert c.state=="ACTIVE"

class PolicyTests(unittest.TestCase):
    def test_disarmed_does_not_inject(self):
        c=Controller()
        self.assertEqual(c.update(obs(1,"like"),1),[])
    def test_activation_requires_hold(self):
        c=Controller();c.arm(1)
        c.update(obs(1),1);c.update(obs(1.3),1.3)
        self.assertEqual(c.state,"READY")
        c.update(obs(1.51),1.51)
        self.assertEqual(c.state,"ACTIVE")
    def test_low_confidence_never_activates(self):
        c=Controller();c.arm(1)
        c.update(obs(1,score=.97),1);c.update(obs(1.6,score=.97),1.6)
        self.assertEqual(c.state,"READY")
    def test_stop_and_fist_disarm(self):
        for label in ("stop","fist"):
            c=Controller();activate(c)
            c.update(obs(1.6,label,.86),1.6)
            self.assertEqual(c.state,"DISARMED")
            self.assertEqual(c.update(obs(2,"palm"),2),[])
    def test_lost_hand_releases_drag(self):
        c=Controller();activate(c);c.dragging=True
        result=c.update(obs(1.6,"no_gesture",count=0,points=()),1.6)
        self.assertIn(("release",),result);self.assertEqual(c.state,"DISARMED")
    def test_multiple_hands_disarm(self):
        c=Controller();activate(c)
        c.update(obs(1.6,count=2),1.6)
        self.assertEqual(c.state,"DISARMED")
    def test_watchdog_and_profile_release(self):
        c=Controller();activate(c);c.dragging=True
        self.assertIn(("release",),c.watchdog(2.2))
        activate(c,3);c.dragging=True
        self.assertIn(("release",),c.set_profile("Media"))
    def test_stale_frame_disarms(self):
        c=Controller();activate(c);c.update(obs(1.6),2.0)
        self.assertEqual(c.state,"DISARMED")
    def test_discrete_command_is_latched_until_neutral(self):
        c=Controller();c.set_profile("Presentation");activate(c)
        result=[]
        for t in [2.0,2.55,3.1,4.0]:
            result+=c.update(obs(t,"like"),t)
        self.assertEqual(result.count(("command","next_slide")),1)
        c.update(obs(4.1,"no_gesture"),4.1);c.update(obs(4.41,"no_gesture"),4.41)
        c.update(obs(4.5,"like"),4.5)
        self.assertIn(("command","next_slide"),c.update(obs(5.05,"like"),5.05))
    def test_profile_mode_selection(self):
        c=Controller();activate(c)
        c.update(obs(2,"one"),2);c.update(obs(2.55,"one"),2.55)
        self.assertEqual(c.mode,"cursor")
    def test_pinch_click_and_drag_release(self):
        c=Controller();activate(c);c.mode="cursor";c.pointer=(.5,.5)
        p=list(P);p[8]=p[4];p[12]=(.9,.9)
        c.update(obs(2,"no_gesture",points=tuple(p)),2)
        self.assertEqual(c.pinched,"left")
        p[8]=(.89,.5)
        events=c.update(obs(2.2,"no_gesture",points=tuple(p)),2.2)
        self.assertIn(("click","left"),events)
        c.pointer=(.5,.5);p[8]=p[4]
        c.update(obs(3,"no_gesture",points=tuple(p)),3)
        self.assertIn(("press",),c.update(obs(3.5,"no_gesture",points=tuple(p)),3.5))
        p[8]=(.89,.5)
        self.assertIn(("release",),c.update(obs(3.6,"no_gesture",points=tuple(p)),3.6))

if __name__=="__main__":unittest.main()
