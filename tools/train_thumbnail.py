"""Train on CIFAKE's official train split, evaluate once on the separate test split."""
# CIFAKE: J. J. Bird and A. Lotfi, IEEE Access (2024).
# https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images
# CIFAR-10 photographs: A. Krizhevsky (2009), https://www.cs.toronto.edu/~kriz/cifar.html
import argparse
import io
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thumbnail32 import features


def load(path):
    parquet = pq.ParquetFile(path)
    metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
    names = metadata["info"]["features"]["label"]["names"]
    fake_id = names.index("FAKE")
    xs, ys = [], []
    for batch in parquet.iter_batches(batch_size=128):
        rows = batch.to_pydict()
        pixels = []
        for record in rows["image"]:
            with Image.open(io.BytesIO(record["bytes"])) as im:
                pixels.append(np.asarray(im.convert("RGB")))
        xs.append(features(pixels))
        ys.extend(value == fake_id for value in rows["label"])
    return np.concatenate(xs), np.asarray(ys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.train.resolve() == args.test.resolve():
        parser.error("Training and evaluation require separate splits.")
    x, y = load(args.train)
    scaler = StandardScaler().fit(x)
    model = MLPClassifier(hidden_layer_sizes=(48,), early_stopping=True, max_iter=160,
                          validation_fraction=0.1, random_state=42).fit(scaler.transform(x), y)
    np.savez_compressed(args.output, mean=scaler.mean_, scale=scaler.scale_, w0=model.coefs_[0],
                        w1=model.coefs_[1], b0=model.intercepts_[0], b1=model.intercepts_[1])
    xt, yt = load(args.test)
    preds = model.predict(scaler.transform(xt))
    print(json.dumps({"train":len(y), "test":len(yt), "real_recall":float((~preds[~yt]).mean()),
                      "fake_recall":float(preds[yt].mean()), "accuracy":float((preds==yt).mean())}))


if __name__ == "__main__":
    main()
