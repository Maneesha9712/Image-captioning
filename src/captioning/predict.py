"""One prediction function for the final model, shared by the test evaluation and the app (M6).

Photo -> same preparation as training (decode, squash to 224 x 224, MobileNetV3 preprocessing)
-> frozen MobileNetV3 features (49 regions) -> attention LSTM decoder -> beam-search caption.
It also returns a confidence: the average probability the model gave to each word of its caption.

Run: python -m captioning.predict path/to/photo.jpg [more photos]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from captioning.clean import load_config
from captioning.features import build_encoder
from captioning.models.attention import generate
from captioning.pipeline import PREPROCESS, resize_image
from captioning.vocab import encode

MIN_SIDE = 64      # smaller images are rejected: too little detail to describe


class BadImage(ValueError):
    """The input is not a photo the model can use. The message is shown to the user."""


class Captioner:
    def __init__(self, config="config.yaml", checkpoint=None, vocab_path=None):
        cfg = load_config(config)
        final = cfg["final_model"]
        self.size = cfg["image_size"]
        self.encoder_name = final["encoder"]
        self.resize = final["resize"]
        self.beam = final["beam"]
        self.threshold = final.get("uncertain_below")
        self.max_len = cfg["vocab"]["max_caption_length"]
        self.seq_len = self.max_len + 1
        vocab_path = vocab_path or Path(cfg["paths"]["processed"]) / "vocab.json"
        self.vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.id_to_word = {i: w for w, i in self.vocab.items()}
        self.encoder = build_encoder(self.encoder_name, self.size)
        self.decoder = keras.models.load_model(checkpoint or final["checkpoint"])

    def prepare(self, path):
        """Open a JPEG or PNG and prepare it exactly as in training: (1, 224, 224, 3) float32."""
        try:
            data = tf.io.read_file(str(path))
            if tf.io.is_jpeg(data):
                image = tf.io.decode_jpeg(data, channels=3)    # the same decoder as training
            else:
                image = tf.io.decode_png(data, channels=3)
        except Exception:
            raise BadImage("Please upload a photo as a JPEG or PNG file.") from None
        height, width = int(image.shape[0]), int(image.shape[1])
        if min(height, width) < MIN_SIDE:
            raise BadImage(f"This image is only {width} x {height} pixels. Please upload a "
                           f"photo at least {MIN_SIDE} pixels on each side.")
        image = resize_image(image, self.size, self.resize)
        return PREPROCESS[self.encoder_name](tf.cast(image, tf.float32))[None]

    def features(self, images):
        """Frozen encoder -> (n, 49, channels), stored as float16 exactly like the cached features."""
        grid = self.encoder(images, training=False)
        return tf.reshape(grid, (grid.shape[0], -1, grid.shape[-1])).numpy().astype(np.float16)

    def caption_features(self, features, batch_size=64):
        """Captions and confidences for already-computed features (used by the test evaluation)."""
        captions = generate([self.decoder], features, self.id_to_word, self.seq_len,
                            beam=self.beam, batch_size=batch_size)
        return captions, self.confidence(features, captions, batch_size)

    def confidence(self, features, captions, batch_size=64):
        """Average probability the model gives to each word (and <end>) of its own caption."""
        ids = np.zeros((len(captions), self.max_len + 2), dtype=np.int32)
        lengths = []
        for row, caption in enumerate(captions):
            encoded = encode(caption, self.vocab, self.max_len)
            ids[row, :len(encoded)] = encoded
            lengths.append(len(encoded) - 1)               # predicted words, including <end>
        scores = []
        for i in range(0, len(captions), batch_size):
            logits = self.decoder([tf.convert_to_tensor(features[i:i + batch_size].astype("float32")),
                                   tf.convert_to_tensor(ids[i:i + batch_size, :-1])], training=False)
            log_probs = tf.nn.log_softmax(logits).numpy()
            picked = np.take_along_axis(log_probs, ids[i:i + batch_size, 1:, None], axis=-1)[..., 0]
            for row, n in enumerate(lengths[i:i + batch_size]):
                scores.append(float(np.exp(picked[row, :n].mean())))
        return scores

    def caption(self, path):
        """The app's call: one photo -> caption, confidence, uncertain flag, seconds taken."""
        start = time.perf_counter()
        captions, scores = self.caption_features(self.features(self.prepare(path)))
        return {"caption": captions[0], "confidence": scores[0],
                "uncertain": self.threshold is not None and scores[0] < self.threshold,
                "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    captioner = Captioner(args.config)
    for photo in args.photos:
        try:
            result = captioner.caption(photo)
            flag = "   (UNSURE: please check)" if result["uncertain"] else ""
            print(f"{photo}\n  caption:    {result['caption']}\n"
                  f"  confidence: {result['confidence']:.2f}{flag}\n"
                  f"  time:       {result['seconds']:.2f} s")
        except BadImage as error:
            print(f"{photo}\n  cannot caption: {error}")


if __name__ == "__main__":
    main()