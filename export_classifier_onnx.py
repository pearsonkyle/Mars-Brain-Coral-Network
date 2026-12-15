"""Export a trained tile classifier to ONNX so it can run in a web browser.

The ONNX file runs with ONNX Runtime Web (WASM or WebGPU) in
``web-classifier/``. It takes raw pixel values, shape (N, size, size) float32,
and returns sigmoid scores, shape (N, 2): column 0 is brain coral, column 1
background. The model's own LayerNormalization does the scaling, so the
browser passes HiRISE DN values as they come out of the decoder.

Example::

    python export_classifier_onnx.py -w models/mobilenet_128_spatial_2_1.weights.h5 \
        -o web-classifier/public/models/mobilenet_128_spatial_2.onnx
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CLASSES = ["brain coral", "background"]


@dataclass(frozen=True)
class ModelSpec:
    """Settings parsed from a weights file name such as mobilenet_128_spatial_2_1.weights.h5."""

    model_type: str
    size: int
    domain: str
    rlevel: int

    @classmethod
    def from_weights(cls, path: str | os.PathLike[str]) -> ModelSpec:
        parts = Path(path).name.split("_")
        if len(parts) < 4:
            raise ValueError(f"cannot parse model settings from {path}")
        spec = cls(parts[0], int(parts[1]), parts[2], int(parts[3].split(".")[0]))
        if spec.model_type not in ("mobilenet", "cnn", "resnet"):
            raise ValueError(f"unknown model type {spec.model_type}")
        if spec.domain != "spatial":
            raise ValueError("only spatial-domain classifiers can be exported for the browser")
        return spec


def build_model(weights: str | os.PathLike[str]):
    """Build the Keras model for ``weights`` and load them."""
    from train_classifier import make_cnet, make_mnet, make_rnet

    spec = ModelSpec.from_weights(weights)
    make = {"mobilenet": make_mnet, "cnn": make_cnet, "resnet": make_rnet}[spec.model_type]
    model = make((spec.size, spec.size), len(CLASSES))
    model.load_weights(str(weights))
    return model, spec


def export(weights: str | os.PathLike[str], output: str | os.PathLike[str], opset: int = 17) -> dict:
    """Write ``output`` (.onnx) and a .json file of settings next to it; return the settings."""
    import tensorflow as tf
    import tf2onnx

    model, spec = build_model(weights)
    signature = (tf.TensorSpec((None, spec.size, spec.size), tf.float32, name="tiles"),)

    @tf.function(input_signature=signature)
    def serve(x: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"scores": model(x, training=False)}

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_function(serve, input_signature=signature, opset=opset, output_path=str(output))

    max_diff = check_parity(model, output, spec.size)
    meta = {
        **asdict(spec),
        "classes": CLASSES,
        "input": "tiles",
        "output": "scores",
        "source_weights": Path(weights).name,
        "opset": opset,
        "max_abs_diff_vs_keras": max_diff,
    }
    with open(output.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def check_parity(model, onnx_path: str | os.PathLike[str], size: int, n: int = 16) -> float:
    """Largest absolute difference between Keras and ONNX Runtime on random 10-bit tiles."""
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1023, (n, size, size)).astype(np.float32)
    x[0] = 0  # a no-data tile must not produce NaN
    expected = model.predict(x, verbose=0)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"tiles": x})[0]
    if not np.all(np.isfinite(got)):
        raise RuntimeError("ONNX model produced non-finite scores")
    return float(np.abs(expected - got).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-w", "--weights", default="models/mobilenet_128_spatial_2_1.weights.h5")
    parser.add_argument("-o", "--output", default="web-classifier/public/models/mobilenet_128_spatial_2.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    meta = export(args.weights, args.output, args.opset)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
