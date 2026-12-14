# Lightweight On-Device Image Captioning for Screen-Reader Users

IE7615 Deep Learning for AI, Fall 2026, Northeastern University Vancouver
Author: Maneesha Devindi

## Problem and intended user

Blind and low-vision people who use screen readers need short, accurate descriptions of photos.
This project measures how small and fast an image-captioning model can become while its captions
stay useful, so captioning can run **privately and offline on a phone**. Four model versions are
compared, from ResNet-50 + LSTM with attention down to a quantized MobileNetV3 model.

## Data

- **Dataset:** Flickr8k (Hodosh, Young and Hockenmaier, 2013): 8,091 photos, 5 English captions each,
  written by Amazon Mechanical Turk crowd workers.
- **Images and captions:** Kaggle, `adityajn105/flickr8k`, https://www.kaggle.com/datasets/adityajn105/flickr8k
- **Official split lists** (not included in the Kaggle copy):
  https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
- **Downloaded:** 29 October 2026
- **License:** the Kaggle copy is listed as CC0 (Public Domain). The original Flickr8k dataset was
  released for research use, and the photos belong to their Flickr owners. Data is used for research
  only and is **not** committed to this repository.

### How to obtain the data

1. Download the Kaggle dataset and extract `Images/` and `captions.txt` into `data/raw/`.
2. Download `Flickr8k_text.zip` and extract its contents into `data/raw/`.

You should then have:

```
data/raw/Images/                      (8,091 .jpg files)
data/raw/captions.txt
data/raw/Flickr_8k.trainImages.txt
data/raw/Flickr_8k.devImages.txt
data/raw/Flickr_8k.testImages.txt
```

`data/raw/` is treated as read-only. All outputs go to `data/processed/`.

## Installation

Python 3.13 (Kaggle uses 3.13.15).

```
git clone https://github.com/Maneesha9712/Image-captioning.git
cd Image-captioning
pip install -r requirements.txt
pip install -e .
```

On Windows, use `py -m pip` and `py -m ...` instead of `pip` and `python -m ...`.

## Reproducing the results

Run from the repository folder, in this order:

| Command | Produces | Report section |
|---|---|---|
| `python -m captioning.split` | `data/processed/captions_split.csv`; split counts | 3 |
| `python -m pytest` | 4 tests: no image in two sets | 3 |
| `python -m captioning.clean` | cleaning counts (corrupt files, duplicates, sizes, captions) | 2 |
| `python -m captioning.audit` | 60-image audit sheet; results in `reports/label_audit.csv` | 2 |
| `python -m captioning.vocab` | `data/processed/vocab.json`; % unknown and % truncated | 5 |
| `python -m captioning.pipeline` | one batch: shapes and value range | 6 |
| `notebooks/01_eda.ipynb` | Figures 1 to 6 in `reports/figures/` | 4 |
| `notebooks/02_smoke_test.ipynb` | Figures 7 to 9, smoke test, timing | 6 |

All settings (paths, seed 42, image size 224, batch size 64, vocabulary settings) are in `config.yaml`.

## Running on Kaggle

1. Create a notebook, set **Accelerator** to a GPU, and turn **Internet** on.
2. Add the input dataset `adityajn105/flickr8k`.
3. Clone this repository, download `Flickr8k_text.zip` into `/kaggle/working/`, and update the
   `paths` section of `config.yaml` to the Kaggle folders
   (images: `/kaggle/input/datasets/adityajn105/flickr8k/Images`; processed: `/kaggle/working/processed`).
4. Run commands with `PYTHONPATH=src`, for example `!PYTHONPATH=src python -m captioning.split`.

Measured on a Kaggle T4 GPU: one pass of the training data takes 36.3 s from disk, then 18.5 s from the memory cache.

## Repository structure

```
app/                  microproduct (later milestones)
config.yaml           all paths and settings
data/                 not committed (see "How to obtain the data")
notebooks/            01_eda.ipynb, 02_smoke_test.ipynb
reports/figures/      figures used in the report
reports/label_audit.csv
src/captioning/       installable package
    split.py          applies the official split
    clean.py          cleaning checks
    audit.py          label-audit sample
    vocab.py          vocabulary from training captions only
    pipeline.py       tf.data input pipeline
    stats.py          not used at M3 (encoders use ImageNet preprocessing)
tests/test_split.py   fails if any image appears in more than one set
```

## Generative AI use

Parts of the code and documentation were drafted with Claude Opus 5.5 (Anthropic), with TA approval.
Affected files are marked "AI-assisted" in their docstrings. Details are in the report's disclosure note.
## Milestone 5: pretrained encoders, attention and tuning

### Pretrained weights
The encoders are Keras Applications models with **ImageNet** weights, downloaded automatically by the code
the first time they are used (they are not committed): **ResNet50**, **VGG16** and **MobileNetV3Large**
(TensorFlow 2.20). They are frozen: their features are computed once and reused.

### Reproducing M5 (run from the repository folder; on Kaggle prefix with `PYTHONPATH=src`)

| Step | Command |
|---|---|
| Features (once) | `python -m captioning.features --encoder mobilenet_v3` (also `--flip`, `--resize pad`, `--encoder resnet50`, `--encoder mobilenet_v3_random`) |
| **Best model** (version C) | `python -m captioning.train_m5 --encoder mobilenet_v3 --units 256 --lr [LR] --dropout [DROPOUT] --seed 42` (repeat with `--seed 43`, `--seed 44`) |
| Ablation: without pretraining | same command with `--encoder mobilenet_v3_random` |
| Ablation: without attention | same command with `--no-attention` |
| Ablation: greedy instead of beam search | reported in every run as `greedy_bleu4` |
| Augmentation / squash vs pad | same command with `--flip` / `--resize pad` |
| Version A (ResNet-50) | `python -m captioning.train_m5 --encoder resnet50 --units 512 --seed 42` |
| Model averaging | `python -m captioning.m5_extras average --encoder mobilenet_v3 --runs RUN_S42 RUN_S43 RUN_S44` |
| Blank-image test | `python -m captioning.m5_extras blank --encoder mobilenet_v3 --run RUN_S42 --m4-run simple_deep_squash_d0.3_s42` |
| CPU time and size | `python -m captioning.m5_extras cpu --encoder mobilenet_v3 --run RUN_S42` |
| Error analysis and figures | `notebooks/05_tuning_and_ablation.ipynb` |

Every run, including failed ones, adds a row to `results/results.csv` with its settings, seed,
validation metrics and GPU hours; its settings are also saved in `configs/`.
Checkpoints and TensorBoard logs are kept out of Git and stored in the Kaggle notebook output.

## Milestone 6: final model and test evaluation

### Final model (frozen)
Version C: frozen MobileNetV3Large (ImageNet) + attention LSTM-256, learning rate 0.0013,
dropout 0.21, beam search width 3, chosen on the validation set at M5. Settings are in
`config.yaml` under `final_model`.

### Where the saved models are
The trained weights are kept out of GitHub, in the Hugging Face model repository
**https://huggingface.co/Maneesha9712/flickr8k-captioner**:
- `final_c_seed42.keras`, `final_c_seed43.keras`, `final_c_seed44.keras`: the three seeds of the final model
- `vocab.json`: the vocabulary built from training captions

The app uses **seed 44**, the median validation BLEU-4 of the three seeds (42: 20.47, 44: 20.11, 43: 19.79).
The M4 simple deep checkpoints (seeds 42-44), used only for the test comparison, are stored
in the Kaggle notebook output.

To run locally, download the three `.keras` files into
`checkpoints/mobilenet_v3_256_att_squash_d0.21_lr0.0013_s<seed>/best.keras`.

### Commands
| Step | Command |
|---|---|
| Caption one photo | `python -m captioning.predict path/to/photo.jpg` |
| Choose the "unsure" threshold (validation) | `python -m captioning.calibrate` |
| Evaluate every model on validation | `python -m captioning.final_eval --split val` |
| Evaluate every model on test (only after the `m6-frozen` tag) | `python -m captioning.final_eval --split test` |

The test split is locked in the code until the `m6-frozen` tag exists.

### The app (microproduct)
**Live app:** https://photo-describer-flickr8k.streamlit.app/

Upload a photo (JPEG or PNG) and get a one-sentence description, shown on screen and read aloud
with the browser's own voice. Captions with a confidence below 0.37 (chosen on the validation set)
are marked "Unsure". The app calls the same prediction function as the test evaluation
(`src/captioning/predict.py`) and downloads the final model (seed 44) from Hugging Face.
Hosted free on Streamlit Community Cloud: about 1.9 seconds per caption.

**Run it on your own computer** (from the repository folder):
```
pip install -r requirements.txt
pip install -e .
pip install streamlit huggingface_hub
streamlit run app/streamlit_app.py
```