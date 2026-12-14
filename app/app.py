"""Photo-to-caption web app for blind and low-vision users (M6 microproduct).

Built with Gradio. It calls the same prediction function as the test evaluation
(captioning.predict.Captioner), so every photo is prepared exactly as in training.
The final model (version C, seed 44) and vocabulary are downloaded from
https://huggingface.co/Maneesha9712/flickr8k-captioner, not stored in GitHub.
AI-assisted: drafted with Claude Opus 5.5 (Anthropic).
Run locally from the repository folder:  python app/app.py
"""
import urllib.request
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download

from captioning.predict import BadImage, Captioner

MODEL_REPO = "Maneesha9712/flickr8k-captioner"
CONFIG_URL = ("https://raw.githubusercontent.com/Maneesha9712/Image-captioning/"
              "m6-frozen/config.yaml")               # the frozen settings

LIMITS = """
### What this app can and cannot do
**It can:** write one short English sentence about the main subject, action and setting
of an everyday photo, such as people, animals or outdoor scenes.

**It cannot:** read text in a photo, recognise who someone is, or judge anything medical,
legal or about safety.

**Please keep in mind:**
- A caption can be wrong even when it is not marked as unsure: in testing, about 1 in 3
  captions named the wrong main subject.
- It often mixes up words for people (man, woman, girl, boy), and it worked less well on
  photos of women and girls.
- It learned from 6,000 Flickr photos and has not been tested on any other photos.
- Do not rely on it where a mistake could cause harm. Ask a sighted person when it matters.
"""


def load_captioner():
    """Use the project's config.yaml when run from the repository, else the frozen copy."""
    config = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config.exists():
        config = Path("config.yaml")
        if not config.exists():
            urllib.request.urlretrieve(CONFIG_URL, config)
    return Captioner(config=str(config),
                     checkpoint=hf_hub_download(MODEL_REPO, "final_c_seed44.keras"),
                     vocab_path=hf_hub_download(MODEL_REPO, "vocab.json"))


captioner = load_captioner()


def describe(path):
    """Uploaded file -> (photo to show, caption text, details line). Never raises."""
    if path is None:
        return None, "Please upload a photo.", ""
    try:
        result = captioner.caption(path)
    except BadImage as error:
        return None, f"**Cannot describe this file.** {error}", ""
    except Exception:
        return None, "**Something went wrong while reading this file.** Please try another photo.", ""

    sentence = result["caption"][:1].upper() + result["caption"][1:] + "."
    if result["uncertain"]:
        text = (f"**Unsure:** {sentence}\n\nThe model is not confident about this photo, "
                "so this description may be wrong. Please ask a sighted person to check.")
    else:
        text = f"**{sentence}**"
    details = (f"Confidence {result['confidence']:.2f} (below {captioner.threshold:.2f} is marked "
               f"as unsure) · described in {result['seconds']:.1f} seconds")
    return path, text, details


with gr.Blocks(title="Photo describer") as demo:
    gr.Markdown("# Photo describer\nUpload a photo (JPEG or PNG) and get a one-sentence description.")
    with gr.Row():
        with gr.Column():
            upload = gr.File(label="Your photo (JPEG or PNG)", type="filepath")
            button = gr.Button("Describe the photo", variant="primary")
        with gr.Column():
            shown = gr.Image(label="Photo", type="filepath", interactive=False)
            caption = gr.Markdown()
            details = gr.Markdown()
    gr.Markdown(LIMITS)
    button.click(describe, inputs=upload, outputs=[shown, caption, details])
    upload.upload(describe, inputs=upload, outputs=[shown, caption, details])

if __name__ == "__main__":
    demo.launch()