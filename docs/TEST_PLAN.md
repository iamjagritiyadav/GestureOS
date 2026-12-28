# MVP acceptance checklist

Development verification (Linux / Python 3.12): all 15 unit tests passed, genuine TFLite inference returned eight scores, MediaPipe hand tracker initialized and returned zero hands on a blank frame, four Qt pages rendered offscreen. These checks do not establish real Windows reliability.

## Windows tests (pending)
Run with **actual Windows input OFF** for the first pass. Use a blank document, browser test page or new slide deck for the second pass. Avoid sensitive apps and unsaved work.

| Check | Expected behavior |
|---|---|
| Setup | Dependencies install and verifier reports success |
| Start camera | Live video, tracking box and gesture scores update |
| No hands / two hands | No action; active controller returns to disarmed |
| Arm + palm | READY until palm held, then ACTIVE |
| Low confidence | No discrete action |
| Stop / fist | Immediate disarm when recognized; held button released |
| Ctrl+Shift+Q / physical pointer top-left | Disarm without needing a gesture |
| Desktop | Index pointer, two-up scroll, pinch clicks, sustained pinch drag |
| Presentation | Like/dislike switch slides, sideways two-up enables slide navigation |
| Media | Volume and playback actions only in configured profile |
| Change profile / camera stop | Disarm and require new manual arm |
| Unplug / block camera | No stale commands and no held mouse button |
| Close app | Camera and mouse resources released |
| Build and launch | Windows executable opens with included assets |

Record number of deliberate attempts, successful intended commands, unintended commands in an idle session, and end-to-end response time. Use different lighting, distances, left/right hand orientations and independent users; report the actual results separately from held-out dataset metrics.

If a gesture is misclassified, take a screenshot of the visible preview and score and note lighting and hand posture. Do not enable real PC output until the preview behavior is satisfactory.
