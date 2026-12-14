"""Photo-to-caption web app for blind and low-vision users (M6 microproduct).

Built with Streamlit. It calls the same prediction function as the test evaluation
(captioning.predict.Captioner): the uploaded file's bytes are passed on unchanged, so every
photo is prepared exactly as in training. The final model (version C, seed 44) and the
vocabulary are downloaded from https://huggingface.co/Maneesha9712/flickr8k-captioner.
AI-assisted: drafted with Claude Opus 5.5 (Anthropic).
Run locally from the repository folder:  streamlit run app/streamlit_app.py
"""
import tempfile
import urllib.request
from pathlib import Path

import json

import streamlit as st
import streamlit.components.v1 as components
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


@st.cache_resource(show_spinner="Loading the model (about a minute the first time)...")
def load_captioner():
    """Use the project's config.yaml when run from the repository, else the frozen copy."""
    config = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config.exists():
        config = Path(tempfile.gettempdir()) / "config.yaml"
        urllib.request.urlretrieve(CONFIG_URL, config)
    return Captioner(config=str(config),
                     checkpoint=hf_hub_download(MODEL_REPO, "final_c_seed44.keras"),
                     vocab_path=hf_hub_download(MODEL_REPO, "vocab.json"))

def read_aloud(text):
    """A large button that reads the caption aloud with the browser's own voice (Web Speech API).
    It also tries to speak straight away; some browsers only allow speech after a click."""
    safe = json.dumps(text).replace("</", "<\\/")
    components.html(f"""
        <button id="say" aria-label="Read the description aloud"
                style="font-size:18px;padding:10px 20px;border-radius:8px;cursor:pointer">
            🔊 Read aloud</button>
        <script>
            const text = {safe};
            function say() {{
                window.speechSynthesis.cancel();
                window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
            }}
            document.getElementById("say").onclick = say;
            try {{ say(); }} catch (error) {{}}
        </script>""", height=70)

def describe(captioner, data, suffix):
    """Save the uploaded bytes unchanged, then caption them with predict.py."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
        file.write(data)
        path = file.name
    try:
        return captioner.caption(path)
    finally:
        Path(path).unlink(missing_ok=True)


st.set_page_config(page_title="Photo describer", page_icon="📷")
st.title("Photo describer")
st.write("Upload a photo (JPEG or PNG) and get a one-sentence description.")

captioner = load_captioner()
upload = st.file_uploader("Your photo (JPEG or PNG)")

if upload is not None:
    try:
        result = describe(captioner, upload.getvalue(), Path(upload.name).suffix)
    except BadImage as error:
        st.error(f"Cannot describe this file. {error}")
    except Exception:
        st.error("Something went wrong while reading this file. Please try another photo.")
    else:
        st.image(upload.getvalue())
        sentence = result["caption"][:1].upper() + result["caption"][1:] + "."
        if result["uncertain"]:
            st.warning(f"**Unsure:** {sentence}\n\nThe model is not confident about this photo, "
                       "so this description may be wrong. Please ask a sighted person to check.")
            read_aloud(f"Unsure. {sentence} The model is not confident about this photo. "
                       "Please ask a sighted person to check.")
        else:
            st.success(f"**{sentence}**")
            read_aloud(sentence)
            st.caption(f"Confidence {result['confidence']:.2f} (below {captioner.threshold:.2f} is "
                   f"marked as unsure) · described in {result['seconds']:.1f} seconds")

st.markdown(LIMITS)