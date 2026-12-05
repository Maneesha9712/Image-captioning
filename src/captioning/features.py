"""Extract and cache pretrained encoder features (M5 Section 3).

The encoders are frozen (ImageNet weights, not retrained), so each photo's
features never change: they are computed once per split and reused by every run.
Run:
  python -m captioning.features --encoder resnet50
  python -m captioning.features --encoder vgg16
  python -m captioning.features --encoder mobilenet_v3
  python -m captioning.features --encoder mobilenet_v3_random   (ablation: no pretraining)
  python -m captioning.features --encoder resnet50 --resize pad
  python -m captioning.features --encoder resnet50 --flip       (mirrored training photos)
  python -m captioning.features --encoder resnet50 --limit 32   (quick test)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from captioning.clean import load_config
from captioning.pipeline import make_image_dataset

ENCODERS = {                                                  # all with ImageNet weights
    "resnet50": tf.keras.applications.ResNet50,
    "vgg16": tf.keras.applications.VGG16,
    "mobilenet_v3": tf.keras.applications.MobileNetV3Large,
    # ablation: the same network with random weights (no pretraining)
    "mobilenet_v3_random": lambda **kw: tf.keras.applications.MobileNetV3Large(
        **{**kw, "weights": None}),
}


def build_encoder(name, image_size):
    base = ENCODERS[name](include_top=False, weights="imagenet",
                          input_shape=(image_size, image_size, 3))
    base.trainable = False
    return base


def feature_path(cfg, split, encoder, resize, flip):
    tag = f"{split}_{encoder}_{resize}" + ("_flip" if flip else "")
    return Path(cfg["paths"]["processed"]) / "features" / f"{tag}.npy"


def extract(cfg, split, model, encoder, resize="squash", flip=False, limit=None):
    names, ds = make_image_dataset(split, cfg, encoder=encoder, resize_mode=resize)
    if flip:
        ds = ds.map(lambda images: tf.image.flip_left_right(images))
    if limit:
        names = names[:limit]
        ds = ds.unbatch().take(limit).batch(cfg["batch_size"])

    start = time.perf_counter()
    parts = []
    for images in ds:
        grid = model(images, training=False)                       # (batch, 7, 7, channels)
        parts.append(tf.reshape(grid, (grid.shape[0], -1, grid.shape[-1])).numpy()
                     .astype(np.float16))                          # (batch, 49, channels)
    features = np.concatenate(parts)
    seconds = time.perf_counter() - start

    out = feature_path(cfg, split, encoder, resize, flip)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, features)
    out.with_suffix(".txt").write_text("\n".join(names), encoding="utf-8")
    print(f"{split}: {features.shape} saved to {out} in {seconds:.1f} s "
          f"({features.nbytes / 1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=list(ENCODERS), default="resnet50")
    parser.add_argument("--resize", choices=["squash", "pad"], default="squash")
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tf.keras.utils.set_random_seed(42)      # fixes the random weights of the ablation encoder
    model = build_encoder(args.encoder, cfg["image_size"])
    print(f"{args.encoder}: {model.count_params():,} parameters (frozen), "
          f"output grid {model.output_shape[1:]}")
    splits = ["train"] if args.flip else ["train", "val"]   # flips are for training only
    for split in splits:
        extract(cfg, split, model, args.encoder, args.resize, args.flip, args.limit)


if __name__ == "__main__":
    main()