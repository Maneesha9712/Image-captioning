"""Final evaluation of every model in the comparison (M6 Section 3).

One command evaluates the human reference, the constant caption, nearest neighbour,
the M4 simple deep model (3 seeds) and the final model (3 seeds, through predict.py)
on one split, with the same metrics as M4 and M5, and writes every result to
results/<split>_results.csv, a mean +/- std summary, and each model's captions.
The TEST split is locked until the m6-frozen tag exists, so nothing can be chosen after it."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from captioning.clean import load_config
from captioning.evaluate import evaluate, load_references
from captioning.features import extract, feature_path
from captioning.models import baseline
from captioning.models.simple_deep import greedy_captions
from captioning.pipeline import load_vocab, make_image_dataset
from captioning.predict import Captioner
from captioning.train_m5 import load_features

SEEDS = (42, 43, 44)
M4_RUN = "simple_deep_squash_d0.3_s{}"
FINAL_RUN = "mobilenet_v3_256_att_squash_d0.21_lr0.0013_s{}"
METRICS = ["bleu4", "bleu1", "hallucination_rate", "distinct_captions",
           "false_man", "false_dog", "wrong_gender"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def check_frozen():
    """The test set may only be used after the m6-frozen tag, on a later commit."""
    if (git("rev-parse", "--verify", "m6-frozen").returncode != 0
            or git("merge-base", "--is-ancestor", "m6-frozen", "HEAD").returncode != 0):
        raise SystemExit("The test set is locked: create the m6-frozen tag first.")


def checkpoint(run, seed):
    return Path("checkpoints") / run.format(seed) / "best.keras"


def constant_preds(names):
    caption = json.loads(Path("configs/constant.json").read_text())["caption"]
    return {n: caption for n in names}


def knn_preds(cfg, split, names):
    settings = json.loads(Path("configs/knn.json").read_text())
    vocab = load_vocab(cfg)
    df = pd.read_csv(Path(cfg["paths"]["processed"]) / "captions_split.csv")
    train_captions = {img: list(g["caption"])
                      for img, g in df[df["split"] == "train"].groupby("image")}
    train_names, train_hist, train_tiny = baseline.load_features(cfg, "train")
    split_names, split_hist, split_tiny = baseline.load_features(cfg, split)
    train_x, split_x = baseline.prepare((train_hist, train_tiny), (split_hist, split_tiny),
                                        settings["features"])
    preds = baseline.knn_predict(train_x, split_x, train_names, split_names,
                                 train_captions, vocab, settings["k"])
    return {n: preds[n] for n in names}


def m4_preds(cfg, split, names, seed):
    model = keras.models.load_model(checkpoint(M4_RUN, seed))
    vocab = load_vocab(cfg)
    id_to_word = {i: w for w, i in vocab.items()}
    all_names, ds = make_image_dataset(split, cfg, encoder="raw")
    ds = ds.unbatch().take(len(names)).batch(cfg["batch_size"])     # names are the first N, sorted
    captions = greedy_captions(model, ds, id_to_word, cfg["vocab"]["max_caption_length"] + 1)
    return dict(zip(all_names[:len(names)], captions))


def final_features(cfg, split, captioner, names):
    path = feature_path(cfg, split, captioner.encoder_name, captioner.resize, False)
    if not path.exists() or np.load(path, mmap_mode="r").shape[0] != 1000:
        print(f"Computing {split} features for the final model...")
        extract(cfg, split, captioner.encoder, captioner.encoder_name, captioner.resize)
    feature_names, features = load_features(cfg, split, captioner.encoder_name, captioner.resize)
    position = {n: i for i, n in enumerate(feature_names)}
    return features[[position[n] for n in names]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--limit", type=int, default=None, help="quick check on the first N photos")
    args = parser.parse_args()
    if args.split == "test":
        check_frozen()

    cfg = load_config()
    refs = load_references(cfg, args.split)
    names = sorted(refs)[:args.limit] if args.limit else sorted(refs)
    refs = {n: refs[n] for n in names}
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()

    missing = [str(checkpoint(run, s)) for run in (M4_RUN, FINAL_RUN) for s in SEEDS
               if not checkpoint(run, s).exists()]
    if missing and args.split == "test":
        raise SystemExit("Missing checkpoints:\n  " + "\n  ".join(missing))
    if missing:
        print("Skipping missing checkpoints:\n  " + "\n  ".join(missing))

    rows = []

    def record(model, slug, seed, preds, references, confidence=None):
        scores = evaluate(preds, references)
        row = {"model": model, "seed": seed, "split": args.split, "photos": len(names),
               "commit": commit, **scores}
        if confidence is not None:
            threshold = cfg["final_model"]["uncertain_below"]
            row["flagged_unsure_pct"] = 100 * float(np.mean(np.array(confidence) < threshold))
        rows.append(row)
        print(f"  {model:22s} seed {seed}: BLEU-4 {scores['bleu4']:5.2f}   "
              f"hallucination {scores['hallucination_rate']:4.1f}%   "
              f"distinct {scores['distinct_captions']}")
        if not args.limit:
            out = pd.DataFrame({"image": list(preds), "caption": list(preds.values())})
            if confidence is not None:
                out["confidence"] = confidence
            out.to_csv(f"results/{args.split}_predictions_{slug}_s{seed}.csv", index=False)

    print(f"Evaluating on {len(names)} {args.split} photos (commit {commit})")
    human = {n: " ".join(refs[n][0]) for n in names}
    record("Human reference", "human", "-", human, {n: refs[n][1:] for n in names})
    record("Constant caption", "constant", "-", constant_preds(names), refs)
    record("Nearest neighbour", "knn", "-", knn_preds(cfg, args.split, names), refs)
    for seed in SEEDS:
        if checkpoint(M4_RUN, seed).exists():
            record("M4 simple deep", "m4", seed, m4_preds(cfg, args.split, names, seed), refs)

    captioner = Captioner()
    features = final_features(cfg, args.split, captioner, names)
    for seed in SEEDS:
        if checkpoint(FINAL_RUN, seed).exists():
            captioner.decoder = keras.models.load_model(checkpoint(FINAL_RUN, seed))
            captions, confidence = captioner.caption_features(features)
            record("Final model (C)", "final_c", seed, dict(zip(names, captions)), refs, confidence)

    table = pd.DataFrame(rows)
    summary = table.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    print("\nSummary (mean +/- std across seeds):")
    for model, r in summary.iterrows():
        cells = [f"{m} {r[(m, 'mean')]:.2f}" + (f" +/- {r[(m, 'std')]:.2f}"
                 if not np.isnan(r[(m, 'std')]) else "") for m in METRICS[:3]]
        print(f"  {model:22s} " + "   ".join(cells))
    if args.limit:
        print("Quick check finished (nothing saved).")
        return
    table.to_csv(f"results/{args.split}_results.csv", index=False)
    summary.round(3).to_csv(f"results/{args.split}_summary.csv")
    print(f"Saved results/{args.split}_results.csv and results/{args.split}_summary.csv")


if __name__ == "__main__":
    main()