"""Saves a trained model as the ONNX file the reader uses.

    python -m training.export work/model.pt
"""
import argparse
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from textreader.recognizer import MODEL

from .train import restore


class Probabilities(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).softmax(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--donor", default="work/donor")
    p.add_argument("--out", default=str(MODEL))
    a = p.parse_args()
    model = restore(a.model, a.donor).eval()
    example = torch.randn(2, 3, 48, 320)
    full = Probabilities(model).eval()
    MODEL.parent.mkdir(exist_ok=True)
    torch.onnx.export(full, (example,), a.out, input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "n", 3: "w"}, "probs": {0: "n", 1: "t"}},
                      opset_version=17, dynamo=False)
    graph = onnx.load(a.out)
    entry = graph.metadata_props.add()
    entry.key, entry.value = "charset", json.dumps(model.charset, ensure_ascii=False)
    onnx.save(graph, a.out)
    other = torch.randn(3, 3, 48, 560)
    with torch.no_grad():
        want = full(other).numpy()
    got = ort.InferenceSession(a.out).run(None, {"image": other.numpy()})[0]
    gap = float(np.abs(want - got).max())
    print(f"saved {a.out}; largest difference from the trained model {gap:.1e}")
    if gap > 1e-3:
        raise SystemExit("the saved model does not match the trained one")


if __name__ == "__main__":
    main()
