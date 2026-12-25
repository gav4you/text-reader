"""The starting point: PP-OCRv6 small's recogniser with its alphabet cut to ours.

The donor knows 18,709 characters, most of them Chinese and Japanese. We keep
its whole picture-reading network and only the output rows for our characters.
Characters the donor lacks start from a small random row and must be learned.
"""
import json
import urllib.request
from pathlib import Path

import torch
from torch import nn

DONOR = "https://huggingface.co/PaddlePaddle/PP-OCRv6_{size}_rec_safetensors/resolve/{rev}/{name}"
REVISIONS = {"small": "fe049fb103f57443fe8840c54ed06b702f3c1de5", "medium": "024cad6a831de75c2c3c26e711ba8c4a82ccd24b"}
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def fetch(folder, donor=None, revision=None, files=FILES):
    """The files of a donor. Without one named, the recogniser's: the larger if the folder has "medium" in its name."""
    folder = Path(folder)
    if donor is None:
        size = "medium" if "medium" in folder.name else "small"
        donor, revision = DONOR.replace("{size}", size), REVISIONS[size]
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        if not (folder / name).exists():
            urllib.request.urlretrieve(donor.format(rev=revision, name=name), folder / name)
    return folder


class LineReader(nn.Module):
    """Picture strips (N, 3, 48, W) to scores (N, W / 8, 1 + characters). Class 0 is the blank."""

    def __init__(self, donor, charset):
        super().__init__()
        self.charset = list(charset)
        self.body = donor.model
        self.neck = donor.head.encoder
        self.head = nn.Linear(donor.config.hidden_size, 1 + len(self.charset))

    def forward(self, image):
        x = self.neck(self.body(image).last_hidden_state).last_hidden_state
        return self.head(x)


def from_donor(folder, charset):
    """The reader before any training, and the characters the donor did not know."""
    from transformers import PPOCRV6SmallRecForTextRecognition
    folder = fetch(folder)
    donor = PPOCRV6SmallRecForTextRecognition.from_pretrained(folder)
    known = json.loads((folder / "preprocessor_config.json").read_text(encoding="utf-8"))["character_list"]
    row = {c: i for i, c in enumerate(known)}
    model = LineReader(donor, charset)
    new = []
    with torch.no_grad():
        old = donor.head.head
        spread = old.weight.std() * 0.1
        model.head.weight[0], model.head.bias[0] = old.weight[0], old.bias[0]
        for i, c in enumerate(model.charset, 1):
            if c in row:
                model.head.weight[i], model.head.bias[i] = old.weight[row[c]], old.bias[row[c]]
            else:
                new.append(c)
                model.head.weight[i] = torch.randn_like(model.head.weight[i]) * spread
                model.head.bias[i] = old.bias.mean()
    return model, new


def extend(model, charset):
    """The same reader with more characters: how a new language is added."""
    wider = nn.Linear(model.head.in_features, 1 + len(charset))
    with torch.no_grad():
        wider.weight.mul_(0.1)
        wider.bias.fill_(model.head.bias.mean())
        wider.weight[0], wider.bias[0] = model.head.weight[0], model.head.bias[0]
        for i, c in enumerate(charset, 1):
            if c in model.charset:
                j = 1 + model.charset.index(c)
                wider.weight[i], wider.bias[i] = model.head.weight[j], model.head.bias[j]
    model.head, model.charset = wider, list(charset)
    return model
