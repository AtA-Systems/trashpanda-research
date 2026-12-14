"""Experiment 8: local surface observations and learned categorical interfaces."""

import random

import torch
from torch import nn

MODES = ("symbol", "text", "image")

# In semantic order. Each row of four pixels is written left to right.
_SYMBOLS = ("A6935C69", "53C5A396", "6C3AC956", "9A5C36A5", "C569639A",
            "39A6C35A", "56CA95C3", "AC3965CA", "659AC53C", "C35A9A65")
_NAMES = ("luna", "omar", "iris", "finn", "jade", "theo", "rosa", "hugo", "cleo", "amir")
_DIGITS = (
    ".##. #..# #..# #..# #..# #..# .##. ....",
    "..#. .##. ..#. ..#. ..#. ..#. .### ....",
    ".##. #..# ...# ..#. .#.. #... #### ....",
    "###. ...# ...# .##. ...# ...# ###. ....",
    "#..# #..# #..# #### ...# ...# ...# ....",
    "#### #... #... ###. ...# ...# ###. ....",
    ".##. #... #... ###. #..# #..# .##. ....",
    "#### ...# ...# ..#. ..#. .#.. .#.. ....",
    ".##. #..# #..# .##. #..# #..# .##. ....",
    ".##. #..# #..# .### ...# ...# .##. ....",
)
_FORMS = {
    "symbol": _SYMBOLS,
    "text": _NAMES,
    "image": tuple(d.replace(" ", "\n") for d in _DIGITS),
}
# Surface index -> semantic ID. Neither the permutations nor the clean forms
# are parameters or inputs to the learned heads.
_ORDER = {
    "symbol": (3, 6, 1, 9, 0, 4, 7, 2, 5, 8),
    "text": (9, 8, 3, 7, 2, 4, 0, 1, 6, 5),
    "image": (5, 0, 8, 2, 6, 9, 1, 4, 3, 7),
}
_INVERSE = {mode: tuple(order.index(i) for i in range(10)) for mode, order in _ORDER.items()}

DESIGN = {
    "modes": list(MODES),
    "forms_by_semantic_id": {mode: list(forms) for mode, forms in _FORMS.items()},
    "semantic_id_by_surface_index": {mode: list(order) for mode, order in _ORDER.items()},
    "features": "32 bipolar bits: hex MSB first / ASCII MSB first / row-major ink",
    "noise": "(2 * random.Random(seed).randbytes byte - 255) / 1024 per coordinate",
    "encoder": [32, 64, 10],
    "decoder": [10, 64, 10],
    "hidden_activation": "ReLU",
}


def output_ids(ids: torch.Tensor, mode: str) -> torch.Tensor:
    """Convert semantic labels to targets for the surface classifier."""
    return ids.new_tensor(_INVERSE[mode])[ids]


def semantic_ids(indices: torch.Tensor, mode: str) -> torch.Tensor:
    return indices.new_tensor(_ORDER[mode])[indices]


def render(index: int, mode: str) -> str:
    """Display the selected surface class, not a semantic ID."""
    return _FORMS[mode][_ORDER[mode][index]]


def _bits(form: str, mode: str) -> list[int]:
    if mode == "image":
        return [int(pixel == "#") for pixel in form if pixel != "\n"]
    raw = bytes.fromhex(form) if mode == "symbol" else form.encode("ascii")
    return [int(bit) for byte in raw for bit in f"{byte:08b}"]


def observations(ids: torch.LongTensor, mode: str, seed: int) -> torch.Tensor:
    """Render CPU tokens independently; the noise stream follows flat token order."""
    bits = [_bits(form, mode) for form in _FORMS[mode]]
    clean = torch.tensor(bits, dtype=torch.float32, device="cpu").mul_(2).sub_(1)
    x = clean[ids]
    if x.numel():
        raw = bytearray(random.Random(seed).randbytes(x.numel()))
        noise = torch.frombuffer(raw, dtype=torch.uint8).float().view_as(x)
        x.add_(noise.mul_(2).sub_(255).div_(1024))
    return x


def _head(mode: str, width: int) -> nn.Sequential:
    if mode not in MODES:
        raise ValueError(f"Unknown modality: {mode}")
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 10))


def encoder(mode: str) -> nn.Module:
    return _head(mode, 32)


def decoder(mode: str) -> nn.Module:
    return _head(mode, 10)
