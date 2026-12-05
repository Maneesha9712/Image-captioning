"""M5 extras: model averaging, blank-image test, CPU time and file size.

AI-assisted: drafted with Claude Opus 5.5 (Anthropic), with TA approval.
Run:
  python -m captioning.m5_extras average --encoder mobilenet_v3 --runs RUN_S42 RUN_S43 RUN_S44
  python -m captioning.m5_extras blank --encoder mobilenet_v3 --run RUN --m4-run simple_deep_squash_d0.3_s42
  python -m captioning.m5_extras cpu --encoder mobilenet_v3 --run RUN --m4-run simple_deep_squash_d0.3_s42
"""
import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # hide the GPU: time it like the M6 app

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from captioning.clean import load_config
from captioning.evaluate import evaluate, load_references, save_run
from captioning.features import build_encoder
from captioning.models.attention import generate
from captioning.models.simple_deep import greedy_captions
from captioning.pipeline import PREPROCESS, load_image, load_vocab, make_image_dataset
from captioning.train_m5 import load_features


def load_run(name):
    return keras.models.load_model(Path("checkpoints") / name / "best.keras")


def weights_mb(model):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.weights.h5"
        model.save_weights(path)
        return path.stat().st_size / 1e6


def to_features(encoder, images):
    grid = encoder(images, training=False)
    return tf.reshape(grid, (grid.shape[0], -1, grid.shape[-1])).numpy()


def average(cfg, args, id_to_word, seq_len):
    names, feats = load_features(cfg, "val", args.encoder, args.resize)
    refs = load_references(cfg, "val")
    models = [load_run(r) for r in args.runs]
    results = {}
    for label, group in [("single model", models[:1]), (f"average of {len(models)}", models)]:
        start = time.perf_counter()
        caps = generate(group, feats, id_to_word, seq_len, beam=args.beam)
        scores = evaluate(dict(zip(names, caps)), refs)
        scores["gpu_decode_seconds_per_photo"] = (time.perf_counter() - start) / len(names)
        results[label] = scores
        print(f"{label:16s} BLEU-4 {scores['bleu4']:.2f}  hallucination "
              f"{scores['hallucination_rate']:.1f}%  distinct {scores['distinct_captions']}  "
              f"{scores['gpu_decode_seconds_per_photo'] * 1000:.1f} ms/photo")
    name = "average_" + args.runs[0].rsplit("_s", 1)[0]
    save_run(name, {"model": "seed average", "runs": args.runs, "beam": args.beam},
             {**results[f"average of {len(models)}"], "status": "completed"})


def blank(cfg, args, id_to_word, seq_len):
    size = cfg["image_size"]
    encoder = build_encoder(args.encoder, size)
    model = load_run(args.run)
    names, feats = load_features(cfg, "val", args.encoder, args.resize)
    m5_preds = pd.read_csv(f"results/predictions_{args.run}.csv").fillna("")["caption"]
    print("M5 model:")
    for label, value in [("grey", 128.0), ("black", 0.0)]:
        image = PREPROCESS[args.encoder](tf.fill((1, size, size, 3), value))
        caption = generate([model], to_features(encoder, image), id_to_word, seq_len,
                           beam=args.beam)[0]
        same = (m5_preds == caption).sum()
        print(f"  {label} image -> '{caption}'  (identical to {same} of {len(m5_preds)} real captions)")
    for name, caption in zip(names[:3], generate([model], feats[:3], id_to_word, seq_len,
                                                 beam=args.beam)):
        print(f"  real photo {name} -> '{caption}'")

    if args.m4_run:
        m4 = load_run(args.m4_run)
        m4_preds = pd.read_csv(f"results/predictions_{args.m4_run}.csv").fillna("")["caption"]
        print("M4 model:")
        for label, value in [("grey", 128.0), ("black", 0.0)]:
            caption = greedy_captions(m4, [tf.fill((1, size, size, 3), value)], id_to_word, seq_len)[0]
            same = (m4_preds == caption).sum()
            print(f"  {label} image -> '{caption}'  (identical to {same} of {len(m4_preds)} real captions)")
        _, ds = make_image_dataset("val", cfg, encoder="raw")
        for caption in greedy_captions(m4, [next(iter(ds))[:3]], id_to_word, seq_len):
            print(f"  real photo -> '{caption}'")


def cpu(cfg, args, id_to_word, seq_len):
    size = cfg["image_size"]
    paths = [str(Path(cfg["paths"]["raw_images"]) / n)
             for n in sorted(load_references(cfg, "val"))[:args.n]]
    rows = []

    encoder = build_encoder(args.encoder, size)
    model = load_run(args.run)
    preprocess = PREPROCESS[args.encoder]

    def m5_caption(path):
        image = preprocess(tf.cast(load_image(path, size, args.resize), tf.float32))[None]
        return generate([model], to_features(encoder, image), id_to_word, seq_len, beam=args.beam)[0]

    m5_caption(paths[0])                                     # warm-up
    start = time.perf_counter()
    for path in paths:
        m5_caption(path)
    rows.append({"model": args.run, "cpu_seconds_per_caption":
                 (time.perf_counter() - start) / len(paths),
                 "encoder_mb": weights_mb(encoder), "decoder_mb": weights_mb(model)})

    if args.m4_run:
        m4 = load_run(args.m4_run)

        def m4_caption(path):
            image = tf.cast(load_image(path, size), tf.float32)[None]
            return greedy_captions(m4, [image], id_to_word, seq_len)[0]

        m4_caption(paths[0])
        start = time.perf_counter()
        for path in paths:
            m4_caption(path)
        rows.append({"model": args.m4_run, "cpu_seconds_per_caption":
                     (time.perf_counter() - start) / len(paths),
                     "encoder_mb": 0.0, "decoder_mb": weights_mb(m4)})

    table = pd.DataFrame(rows)
    table["total_mb"] = table["encoder_mb"] + table["decoder_mb"]
    print(table.round(3).to_string(index=False))
    out = Path("results/cpu_benchmark.csv")
    table.to_csv(out, mode="a", header=not out.exists(), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["average", "blank", "cpu"])
    parser.add_argument("--encoder", default="mobilenet_v3",
                        choices=["resnet50", "vgg16", "mobilenet_v3"])
    parser.add_argument("--resize", default="squash", choices=["squash", "pad"])
    parser.add_argument("--run", help="checkpoint name of the M5 model")
    parser.add_argument("--runs", nargs="+", help="seed models to average")
    parser.add_argument("--m4-run", default=None, help="checkpoint name of the M4 model")
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--n", type=int, default=20, help="photos to time on CPU")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vocab = load_vocab(cfg)
    id_to_word = {i: w for w, i in vocab.items()}
    seq_len = cfg["vocab"]["max_caption_length"] + 1
    {"average": average, "blank": blank, "cpu": cpu}[args.task](cfg, args, id_to_word, seq_len)


if __name__ == "__main__":
    main()