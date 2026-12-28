"""Load Jagriti's actual optimized model; match the Kaggle input contract."""
import json
import numpy as np
from .paths import ASSETS

EXPECTED = ("dislike", "fist", "like", "no_gesture", "one", "palm", "stop", "two_up")


def load_contract():
    cfg = json.loads((ASSETS / "model_config.json").read_text())
    labels = tuple(json.loads((ASSETS / "class_names.json").read_text()))
    if (labels != EXPECTED or tuple(cfg["class_names"]) != labels
            or cfg["class_mapping"] != {k: i for i, k in enumerate(labels)}
            or cfg["input_size"] != [224, 224, 3] or cfg["color_format"] != "RGB"
            or cfg["pixel_range"] != [0, 255] or cfg["input_dtype"] != "float32"
            or not cfg["built_in_preprocessing"]):
        raise ValueError("Model metadata does not match GestureOS input/output contract")
    return cfg, labels


def crop_bounds(points, padding=0.15):
    """Landmark-derived box (approximation of annotated training boxes)."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (21, 2) or not np.isfinite(arr).all():
        raise ValueError("Invalid hand landmarks")
    low, high = arr.min(axis=0), arr.max(axis=0)
    span = high - low
    if np.any(span < .015):
        raise ValueError("Hand crop too small")
    low = np.clip(low - padding * span, 0, 1)
    high = np.clip(high + padding * span, 0, 1)
    if np.any(high <= low):
        raise ValueError("Hand outside frame")
    return (*low, *high)


def preprocess(rgb, bounds, size=224):
    """Bilinear sample using tf.image.crop_and_resize align-corners coordinates.
    No /255: MobileNetV3 has preprocessing embedded in the exported model.
    """
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 2:
        raise ValueError("Expected RGB HxWx3 frame")
    x1, y1, x2, y2 = bounds
    h, w = a.shape[:2]
    ys = np.linspace(y1*(h-1), y2*(h-1), size, dtype=np.float32)
    xs = np.linspace(x1*(w-1), x2*(w-1), size, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    y0, x0 = yy.astype(np.int32), xx.astype(np.int32)
    yn, xn = np.minimum(y0+1,h-1), np.minimum(x0+1,w-1)
    dy, dx = (yy-y0)[...,None], (xx-x0)[...,None]
    out = (a[y0,x0]*(1-dy)*(1-dx) + a[y0,xn]*(1-dy)*dx
           + a[yn,x0]*dy*(1-dx) + a[yn,xn]*dy*dx)
    return np.ascontiguousarray(out[None],dtype=np.float32)


class Classifier:
    def __init__(self):
        self.cfg, self.labels = load_contract()
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite import Interpreter
            except ImportError as exc:
                raise RuntimeError("Install LiteRT using setup_windows.bat") from exc
        self.interpreter = Interpreter(model_path=str(ASSETS / "gesture_model.tflite"), num_threads=4)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if (tuple(self.input["shape"]) != (1,224,224,3) or self.input["dtype"] != np.float32
                or tuple(self.output["shape"]) != (1,8) or self.output["dtype"] != np.float32):
            raise ValueError("Unexpected TFLite tensor shape or data type")

    def predict(self, rgb, points):
        bounds = crop_bounds(points, self.cfg["crop_padding"])
        self.interpreter.set_tensor(self.input["index"], preprocess(rgb,bounds))
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output["index"])[0].copy()
        if not np.isfinite(probs).all() or np.any(probs < 0) or not np.isclose(probs.sum(), 1, atol=.02):
            raise RuntimeError("Invalid model output")
        i=int(np.argmax(probs))
        return self.labels[i], float(probs[i]), probs, bounds
