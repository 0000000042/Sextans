"""Native-resolution CIFAKE texture and colour classifier.

Shared module: canonical copy in UrsaMajor/src (with thumbnail32.npz); Sextans carries identical copies
(Sextans/tools/sync_shared.py).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np


VERTICAL_BANDS = np.array_split(np.argsort(np.abs(np.fft.fftfreq(32))), 4)
HORIZONTAL_BANDS = np.array_split(np.arange(17), 4)


def features(rgb):
    """Extract 90 colour, edge and frequency features per native 32×32 image."""
    x = np.asarray(rgb, dtype=np.float32) / 255
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
        raise ValueError("Expected a batch of 32×32 RGB images")
    mean = x.mean(axis=(1, 2), keepdims=True)
    blocks = [mean[:, 0, 0], x.std(axis=(1, 2))]
    for delta in (1, 2, 4):
        for diff in (x[:, delta:] - x[:, :-delta], x[:, :, delta:] - x[:, :, :-delta]):
            magnitude = np.abs(diff)
            blocks.extend([magnitude.mean(axis=(1, 2)), magnitude.std(axis=(1, 2))])
    spectrum = np.log1p(np.abs(np.fft.rfft2(x - mean, axes=(1, 2))))
    for rows in VERTICAL_BANDS:
        band = spectrum[:, rows]
        for cols in HORIZONTAL_BANDS:
            blocks.append(band[:, :, cols].mean(axis=(1, 2)))
    return np.concatenate(blocks, axis=1).astype(np.float32)


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("thumbnail32.npz"), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def scores(rgb):
    """Return one signed classifier score per native 32×32 input."""
    params = _weights()
    x = (features(rgb) - params["mean"]) / params["scale"]
    hidden = np.maximum(0, x @ params["w0"] + params["b0"])
    return (hidden @ params["w1"] + params["b1"]).ravel()


def score(image):
    return float(scores([np.asarray(image.convert("RGB"))])[0])
