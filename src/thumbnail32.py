"""CIFAKE native-resolution image features and lightweight inference."""
from functools import lru_cache
from pathlib import Path
import numpy as np


def features(rgb):
    """Batch of 32×32 RGB uint8 images -> texture and colour statistics."""
    x = np.asarray(rgb, dtype=np.float32) / 255
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
        raise ValueError("Expected a batch of 32×32 RGB images")
    blocks = [x.mean((1, 2)), x.std((1, 2))]
    for delta in (1, 2, 4):
        for axis in (1, 2):
            diff = np.abs(np.diff(x, n=1, axis=axis)) if delta == 1 else (
                np.abs(x[:,delta:] - x[:,:-delta]) if axis == 1 else np.abs(x[:,:,delta:] - x[:,:,:-delta]))
            blocks.extend([diff.mean((1, 2)), diff.std((1, 2))])
    spectrum = np.log1p(np.abs(np.fft.rfft2(x - x.mean((1,2), keepdims=True), axes=(1,2))))
    # Fold negative vertical frequencies into the same band.
    for band in np.array_split(np.argsort(np.abs(np.fft.fftfreq(32))), 4):
        for columns in np.array_split(np.arange(17), 4):
            blocks.append(spectrum[:,band][:,:,columns].mean((1,2)))
    return np.concatenate(blocks, axis=1).astype(np.float32)


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("thumbnail32.npz"), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def score(image):
    params = _weights()
    x = (features([np.asarray(image.convert("RGB"))]) - params["mean"]) / params["scale"]
    hidden = np.maximum(0, x @ params["w0"] + params["b0"])
    return float((hidden @ params["w1"] + params["b1"]).item())
