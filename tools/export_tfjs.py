"""Export the original trained checkpoint to a TensorFlow.js weight manifest.
No training, converter dependency, or optimizer state is needed.
Run from any directory: python tools/export_tfjs.py [--model PATH].
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["01_palm", "02_l", "03_fist", "04_fist_moved", "05_thumb", "06_index",
          "07_ok", "08_palm_moved", "09_c", "10_down"]
SHAPES = [(3,3,1,32), (32,), (3,3,32,64), (64,), (3,3,64,128), (128,),
          (32768,128), (128,), (128,10), (10,)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"models/best_hand_gesture_cnn.keras")
    parser.add_argument("--classes", type=Path, default=ROOT/"data/processed/class_names.npy")
    parser.add_argument("--output", type=Path, default=ROOT/"public/model")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Trained model not found: {args.model}. Restore the real checkpoint or retrain using src/train.py.")
    import numpy as np
    import tensorflow as tf

    if args.classes.is_file():
        classes = np.load(args.classes, allow_pickle=False).tolist()
        if classes != LABELS:
            parser.error("Class order differs from the original classification report. Do not export.")
    else:
        print("Class file missing; using the exact sorted class order from the original classification report.")
    model = tf.keras.models.load_model(args.model, compile=False)
    kinds = [type(layer).__name__ for layer in model.layers]
    if kinds != ["Conv2D","MaxPooling2D","Conv2D","MaxPooling2D","Conv2D","MaxPooling2D",
                 "Flatten","Dense","Dropout","Dense"]:
        parser.error("Checkpoint does not match the original CNN layer sequence.")
    if tuple(model.input_shape[1:]) != (128,128,1) or tuple(model.output_shape[1:]) != (10,):
        parser.error("Unexpected model input/output shapes.")
    # Ensure the settings that affect inference match the browser implementation.
    for idx in (0,2,4):
        layer = model.layers[idx]
        if (tuple(layer.kernel_size) != (3,3) or tuple(layer.strides) != (1,1)
                or layer.padding != "same" or layer.activation.__name__ != "relu"
                or tuple(layer.dilation_rate) != (1,1) or layer.groups != 1
                or layer.data_format != "channels_last"):
            parser.error("Unexpected convolution configuration.")
        pool = model.layers[idx+1]
        if (tuple(pool.pool_size) != (2,2) or tuple(pool.strides) != (2,2)
                or pool.padding != "valid" or pool.data_format != "channels_last"):
            parser.error("Unexpected pooling configuration.")
    if model.layers[7].activation.__name__ != "relu" or model.layers[9].activation.__name__ != "softmax":
        parser.error("Unexpected dense layer activation.")
    weights = model.get_weights()
    if [tuple(w.shape) for w in weights] != SHAPES:
        parser.error("Checkpoint weight shapes do not match the original CNN.")
    if any(not np.isfinite(w).all() for w in weights):
        parser.error("Checkpoint contains non-finite weights.")
    input_data = (((np.arange(128*128)*37+11)%256)/255).astype(np.float32).reshape(1,128,128,1)
    parity = model(input_data, training=False).numpy().reshape(-1).tolist()
    if not np.isfinite(parity).all():
        parser.error("Checkpoint produced non-finite probabilities.")
    raw = b"".join(np.ascontiguousarray(w, dtype="<f4").tobytes() for w in weights)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = []
    size = 4*1024*1024
    for i, offset in enumerate(range(0,len(raw),size)):
        chunk = raw[offset:offset+size]
        name = f"weights-{i:03d}-{hashlib.sha256(chunk).hexdigest()[:12]}.bin"
        (args.output/name).write_bytes(chunk)
        paths.append(name)
    manifest = {"format":"gesture-cnn-weights-v1", "labels":LABELS, "parity":parity,
                "weightsManifest":[{"paths":paths,"weights":[
                    {"name":f"weight_{i}","shape":list(shape),"dtype":"float32"}
                    for i,shape in enumerate(SHAPES)]}]}
    temp = args.output/"model.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(args.output/"model.json")
    for old in args.output.glob("weights-*.bin"):
        if old.name not in paths:
            old.unlink()
    print(f"Exported {len(raw):,} bytes across {len(paths)} shards to {args.output}.")
    print("Commit public/model/model.json and all referenced .bin files to Git.")


if __name__ == "__main__":
    main()
