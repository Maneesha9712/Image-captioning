"""M5 model: pretrained-feature encoder + LSTM decoder with attention (M5 Section 3).

Input: frozen encoder features, 49 regions per photo (a 7 x 7 grid).
At every word, additive attention scores the 49 regions
using the LSTM output, a simpler variant of Xu et al. (2015).
attention=False replaces attention with the plain average of all regions (ablation).
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(vocab_size, seq_len, feature_dim, units=512, dropout=0.3,
                attention=True, regions=49):
    features = keras.Input(shape=(regions, feature_dim), name="features")
    caption_in = keras.Input(shape=(seq_len,), dtype="int32", name="caption_in")

    # Encoder side: project each of the 49 regions, then summarise them
    regions_out = layers.Dense(units, activation="relu", name="project")(features)
    regions_out = layers.Dropout(dropout)(regions_out)
    summary = layers.GlobalAveragePooling1D(name="average_regions")(regions_out)
    h0 = layers.Dense(units, activation="tanh", name="init_h")(summary)
    c0 = layers.Dense(units, activation="tanh", name="init_c")(summary)

    # Decoder: words -> LSTM, started from the photo summary
    words = layers.Embedding(vocab_size, units, mask_zero=True, name="embedding")(caption_in)
    words = layers.Dropout(dropout)(words)
    hidden = layers.LSTM(units, return_sequences=True, name="lstm")(words, initial_state=[h0, c0])

    if attention:
        context, scores = layers.AdditiveAttention(name="attention")(
            [hidden, regions_out], return_attention_scores=True)   # (batch, words, 49)
    else:
        context = layers.RepeatVector(seq_len, name="same_average")(summary)
        scores = None

    x = layers.Concatenate(name="state_and_context")([hidden, context])
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(units, activation="tanh", name="combine")(x)
    logits = layers.Dense(vocab_size, name="word_scores")(x)

    model = keras.Model([features, caption_in], logits, name="attention_captioner")
    attention_model = (keras.Model([features, caption_in], scores, name="attention_maps")
                       if attention else None)
    return model, attention_model


def generate(models, features, id_to_word, seq_len, beam=1, batch_size=64, alpha=0.7):
    """One caption per photo. beam=1 is greedy; beam>1 is beam search.
    Several models = model averaging (their word probabilities are averaged)."""
    word_to_id = {w: i for i, w in id_to_word.items()}
    start, end, unk = word_to_id["<start>"], word_to_id["<end>"], word_to_id["<unk>"]
    captions = []
    for i in range(0, len(features), batch_size):
        f = np.repeat(features[i:i + batch_size].astype("float32"), beam, axis=0)
        n = len(f) // beam
        f_tensor = tf.convert_to_tensor(f)
        tokens = np.zeros((n * beam, seq_len), dtype=np.int32)
        tokens[:, 0] = start
        scores = np.zeros((n, beam))
        scores[:, 1:] = -1e9                       # at first, only one beam is alive
        done = np.zeros((n, beam), dtype=bool)
        lengths = np.zeros((n, beam))
        for t in range(seq_len - 1):
            tok_tensor = tf.convert_to_tensor(tokens)
            probs = np.mean([tf.nn.softmax(m([f_tensor, tok_tensor], training=False)[:, t, :]).numpy()
                             for m in models], axis=0)
            logp = np.log(probs + 1e-12).reshape(n, beam, -1)
            vocab = logp.shape[-1]
            logp[done] = -np.inf                   # finished sentences stay as they are
            logp[done, 0] = 0.0
            flat = (scores[:, :, None] + logp).reshape(n, -1)
            top = np.argsort(-flat, axis=1)[:, :beam]
            prev, word = top // vocab, top % vocab
            scores = np.take_along_axis(flat, top, axis=1)
            tokens3 = tokens.reshape(n, beam, seq_len)[np.arange(n)[:, None], prev]
            done = np.take_along_axis(done, prev, axis=1)
            lengths = np.take_along_axis(lengths, prev, axis=1)
            tokens3[:, :, t + 1] = np.where(done, 0, word)
            tokens = tokens3.reshape(n * beam, seq_len)
            lengths += ~done
            done = done | (word == end)
            if done.all():
                break
        best = np.argmax(scores / np.maximum(lengths, 1) ** alpha, axis=1)   # length-normalised
        tokens3 = tokens.reshape(n, beam, seq_len)
        for row in range(n):
            words = []
            for token in tokens3[row, best[row], 1:]:
                if token in (end, 0):
                    break
                if token != unk:
                    words.append(id_to_word[int(token)])
            captions.append(" ".join(words))
    return captions


if __name__ == "__main__":
    for name, dim, units in [("A: ResNet-50 + LSTM-512", 2048, 512),
                             ("VGG16 + LSTM-512", 512, 512),
                             ("B: MobileNetV3 + LSTM-512", 960, 512),
                             ("C: MobileNetV3 + LSTM-256", 960, 256)]:
        model, _ = build_model(2533, 23, dim, units)
        print(f"{name:28s} trainable decoder parameters: {model.count_params():,}")