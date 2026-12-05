
"""Train and evaluate one M5 captioner on cached pretrained features (M5 Sections 3-5).

Every run, including failed ones, adds a row to results/results.csv with its
settings, seed, validation metrics and GPU hours.
Run (examples):
  python -m captioning.train_m5 --encoder resnet50 --units 512 --seed 42
  python -m captioning.train_m5 --encoder mobilenet_v3 --units 256
  python -m captioning.train_m5 --encoder resnet50 --no-attention      (ablation)
  python -m captioning.train_m5 --encoder mobilenet_v3_random          (ablation)
  python -m captioning.train_m5 --encoder resnet50 --flip              (augmentation)
  python -m captioning.train_m5 --quick                                (local test)
"""
import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from captioning.clean import load_config
from captioning.evaluate import evaluate, load_references, save_run
from captioning.features import feature_path
from captioning.models.attention import build_model, generate
from captioning.pipeline import _split_frame, load_vocab
from captioning.vocab import encode

SWAP = {"left": "right", "right": "left"}   # mirrored photos: left and right change places


def load_features(cfg, split, encoder, resize, flip=False):
    path = feature_path(cfg, split, encoder, resize, flip)
    names = path.with_suffix(".txt").read_text(encoding="utf-8").split("\n")
    return names, np.load(path)


def encode_captions(cfg, split, names, vocab, swap=False):
    """One row per caption: which photo it belongs to, and its padded token IDs."""
    captions = _split_frame(cfg, split).groupby("image")["caption"].apply(list)
    max_len = cfg["vocab"]["max_caption_length"]
    photo, ids = [], []
    for k, name in enumerate(names):
        for caption in captions[name]:
            if swap:
                caption = " ".join(SWAP.get(w, w) for w in caption.lower().split())
            encoded = encode(caption, vocab, max_len)
            row = np.zeros(max_len + 2, dtype=np.int32)
            row[:len(encoded)] = encoded
            photo.append(k)
            ids.append(row)
    return np.array(photo), np.stack(ids)


class CaptionBatches(keras.utils.PyDataset):
    """Batches of ((features, caption_in), caption_out). Shuffling and flips: training only."""
    def __init__(self, features, photo, ids, batch_size, shuffle, seed,
                 flipped=None, ids_swapped=None, **kwargs):
        super().__init__(**kwargs)
        self.features, self.photo, self.ids = features, photo, ids
        self.flipped, self.ids_swapped = flipped, ids_swapped
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(ids))
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.order) / self.batch_size))

    def __getitem__(self, b):
        sel = self.order[b * self.batch_size:(b + 1) * self.batch_size]
        feats, caps = self.features[self.photo[sel]], self.ids[sel]
        if self.flipped is not None:                       # augmentation: 50% mirrored
            use = self.rng.random(len(sel)) < 0.5
            feats = np.where(use[:, None, None], self.flipped[self.photo[sel]], feats)
            caps = np.where(use[:, None], self.ids_swapped[sel], caps)
        return (feats.astype("float32"), caps[:, :-1]), caps[:, 1:]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


class EpochTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self.start)


def run(args):
    cfg = load_config(args.config)
    keras.utils.set_random_seed(args.seed)
    vocab = load_vocab(cfg)
    id_to_word = {i: w for w, i in vocab.items()}
    seq_len = cfg["vocab"]["max_caption_length"] + 1          # 23

    train_names, train_f = load_features(cfg, "train", args.encoder, args.resize)
    val_names, val_f = load_features(cfg, "val", args.encoder, args.resize)
    photo, ids = encode_captions(cfg, "train", train_names, vocab)
    val_photo, val_ids = encode_captions(cfg, "val", val_names, vocab)
    flipped = ids_swapped = None
    if args.flip:
        flip_names, flipped = load_features(cfg, "train", args.encoder, args.resize, flip=True)
        assert flip_names == train_names
        _, ids_swapped = encode_captions(cfg, "train", train_names, vocab, swap=True)

    train_batches = CaptionBatches(train_f, photo, ids, args.batch, True, args.seed,
                                   flipped, ids_swapped)
    val_batches = CaptionBatches(val_f, val_photo, val_ids, args.batch, False, args.seed)

    model, _ = build_model(len(vocab), seq_len, train_f.shape[-1], args.units,
                           args.dropout, attention=not args.no_attention)
    model.compile(optimizer=keras.optimizers.Adam(args.lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True,
                                                                  ignore_class=0))
    checkpoint_dir = Path("checkpoints") / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timer = EpochTimer()
    callbacks = [
        keras.callbacks.BackupAndRestore(str(checkpoint_dir / "backup")),
        keras.callbacks.ModelCheckpoint(str(checkpoint_dir / "best.keras"),
                                        monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                      restore_best_weights=True),
        keras.callbacks.TensorBoard(log_dir=str(Path("logs") / args.name)),
        timer,
    ]
    history = model.fit(train_batches, validation_data=val_batches,
                        epochs=1 if args.quick else args.epochs,
                        callbacks=callbacks, verbose=2)

    curves = pd.DataFrame(history.history)
    curves["epoch"] = range(1, len(curves) + 1)
    refs = load_references(cfg, "val")
    refs = {n: refs[n] for n in val_names}

    print("Generating validation captions...")
    beam_caps = generate([model], val_f, id_to_word, seq_len, beam=args.beam)
    scores = evaluate(dict(zip(val_names, beam_caps)), refs)
    if args.beam > 1:
        greedy_caps = generate([model], val_f, id_to_word, seq_len, beam=1)
        greedy = evaluate(dict(zip(val_names, greedy_caps)), refs)
        for key in ["bleu4", "hallucination_rate", "distinct_captions"]:
            scores[f"greedy_{key}"] = greedy[key]
    scores["best_val_loss"] = float(curves["val_loss"].min())
    scores["best_epoch"] = int(curves["val_loss"].idxmin()) + 1
    scores["epochs_run"] = len(curves)
    scores["seconds_per_epoch"] = float(np.median(timer.times))

    for name, value in scores.items():
        print(f"  {name:24s} {value:.3f}")
    for name, caption in list(zip(val_names, beam_caps))[:5]:
        print(f"  {name}: {caption}")

    if not args.quick:                     # quick tests save nothing
        Path("results").mkdir(exist_ok=True)
        curves.to_csv(f"results/history_{args.name}.csv", index=False)
        pd.DataFrame({"image": val_names, "caption": beam_caps}).to_csv(
            f"results/predictions_{args.name}.csv", index=False)
    return scores, model.count_params()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["resnet50", "vgg16", "mobilenet_v3",
                                              "mobilenet_v3_random"],
                        default="resnet50")
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--resize", choices=["squash", "pad"], default="squash")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--name", default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quick", action="store_true", help="1 epoch; saves nothing")
    args = parser.parse_args()
    if args.name is None:
        args.name = (f"{args.encoder}_{args.units}_{'noatt' if args.no_attention else 'att'}"
                     f"{'_flip' if args.flip else ''}_{args.resize}"
                     f"_d{args.dropout}_lr{args.lr}_s{args.seed}")

    start = time.perf_counter()
    status, scores, params = "completed", {}, None
    try:
        scores, params = run(args)
    except Exception:
        status = "failed"
        traceback.print_exc()
    gpu_hours = (time.perf_counter() - start) / 3600
    if args.quick:
        print(f"Quick test {status} in {gpu_hours * 60:.1f} min (nothing saved).")
        return
    settings = {**vars(args), "status": status, "trainable_parameters": params}
    save_run(args.name, settings, {**scores, "status": status, "gpu_hours": gpu_hours})
    print(f"Saved {args.name}: {status}, {gpu_hours:.3f} GPU hours")


if __name__ == "__main__":
    main()