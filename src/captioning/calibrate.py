"""Choose the app's "unsure" threshold on the VALIDATION set (M6 Section 5).

Each validation caption from the final model gets a confidence (predict.py). A caption
counts as wrong when its main subject (first noun) is not mentioned by any of the
5 human captions: the most harmful error for a blind user.
Rule, fixed before looking at the results: flag the least-confident quarter of captions
(threshold = 25th percentile of validation confidence), if they are wrong more often.

Run: python -m captioning.calibrate
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd

from captioning.clean import load_config
from captioning.evaluate import evaluate, load_references
from captioning.features import extract, feature_path
from captioning.predict import Captioner
from captioning.train_m5 import load_features
from captioning.vocab import tokenize

GROUP_WORDS = {"group", "couple", "pair", "crowd", "team", "bunch", "lot", "line"}


def main_subject(tokens):
    """First noun of a caption, skipping words like 'group' in 'a group of dogs'."""
    for word, tag in nltk.pos_tag(tokens):
        if tag.startswith("NN") and word not in GROUP_WORDS:
            return word
    return None


def main():
    cfg = load_config()
    captioner = Captioner()

    path = feature_path(cfg, "val", captioner.encoder_name, captioner.resize, False)
    if not path.exists() or np.load(path, mmap_mode="r").shape[0] != 1000:
        print("Computing validation features (about a minute)...")
        extract(cfg, "val", captioner.encoder, captioner.encoder_name, captioner.resize)
    names, feats = load_features(cfg, "val", captioner.encoder_name, captioner.resize)

    print("Captioning the 1,000 validation photos (a few minutes on a laptop)...")
    captions, confidence = captioner.caption_features(feats)
    refs = load_references(cfg, "val")
    bleu4 = evaluate(dict(zip(names, captions)), refs)["bleu4"]
    print(f"Validation BLEU-4 through predict.py: {bleu4:.2f}  (M5 result for seed 44: 20.11)")

    rows = []
    for name, caption, conf in zip(names, captions, confidence):
        human_words = {w for cap in refs[name] for w in cap}
        subject = main_subject(tokenize(caption))
        rows.append({"image": name, "caption": caption, "confidence": conf, "subject": subject,
                     "wrong_subject": subject is not None and subject not in human_words})
    table = pd.DataFrame(rows)
    table["quarter"] = pd.qcut(table["confidence"], 4,
                               labels=["lowest", "second", "third", "highest"])
    by_quarter = table.groupby("quarter", observed=True).agg(
        photos=("image", "size"), low=("confidence", "min"), high=("confidence", "max"),
        wrong_subject_pct=("wrong_subject", lambda s: 100 * s.mean()))
    print(by_quarter.round(3).to_string())

    threshold = round(float(table["confidence"].quantile(0.25)), 2)
    flagged = table["confidence"] < threshold
    print(f"\nThreshold (25th percentile of validation confidence): {threshold}")
    print(f"Flagged: {flagged.mean() * 100:.1f}% of photos. Wrong subject: "
          f"{table.loc[flagged, 'wrong_subject'].mean() * 100:.1f}% of flagged vs "
          f"{table.loc[~flagged, 'wrong_subject'].mean() * 100:.1f}% of the rest")

    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/calibration_val.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    labels = [f"{q}\n{r.low:.2f}-{r.high:.2f}" for q, r in by_quarter.iterrows()]
    ax.bar(labels, by_quarter["wrong_subject_pct"], color="steelblue")
    ax.set_xlabel("Quarter of validation captions by confidence (range)")
    ax.set_ylabel("Captions with a wrong main subject (%)")
    ax.set_title("Final model: confidence vs wrong subject (validation)")
    fig.tight_layout()
    fig.savefig("reports/figures/m6_fig_confidence.png", dpi=200)
    print("Saved results/calibration_val.csv and reports/figures/m6_fig_confidence.png")


if __name__ == "__main__":
    main()