"""Local CLCAE image editor. Run with python app.py after installing clcae[demo]."""

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image

from clcae import CLCAE, Inversion
from clcae.editing import CAR, FACE, InterfaceGAN

DOMAINS = {"ffhq": FACE, "car": CAR}
DEFAULTS = {"ffhq": "smile", "car": "color"}
TIPS = {
    "ffhq": "Use an aligned, square portrait with one face near the center. Output · 1024 × 1024",
    "car": "Use a 4∶3 photo with the whole car in view. Output · 512 × 384",
}
NAMES = {
    "viewpoint1": "Viewpoint +",
    "viewpoint2": "Viewpoint −",
    "cube": "Boxier shape",
    "grass": "Grass background",
    "color": "Paint color",
}
ROOT = Path(__file__).resolve().parent
SHEETS = {"ffhq": ROOT / "docs/encoding_inputs.jpg", "car": ROOT / "doc/teaser.png"}
COUNTS = {"ffhq": 6, "car": 1}
PAPER = (
    "https://openaccess.thecvf.com/content/CVPR2023/papers/"
    "Liu_Delving_StyleGAN_Inversion_for_Image_Editing_A_Foundation_Latent_Space_"
    "CVPR_2023_paper.pdf"
)
CSS = """
.gradio-container { max-width: 1296px !important; margin: auto; }
#mast { display:flex; align-items:center; justify-content:space-between;
        gap:16px; flex-wrap:wrap; margin:18px 0 8px; }
#mast h1 { margin:0; font-size:clamp(24px,3vw,38px); letter-spacing:-.04em; }
#mast strong { color:var(--primary-600); margin-right:.45em; }
#mast nav { display:flex; gap:22px; align-items:center; font-size:14px; }
#mast a { text-underline-offset:4px; color:inherit; }
#mast small { font-size:.78em; letter-spacing:.1em; }
#controls { align-items:stretch; }
#edit-action { min-height:48px; font-size:16px; }
#samples { max-width:850px; margin:0 auto; }
#samples img { border-radius:8px; }
.dark #mast strong { color:var(--primary-300); }
@media (max-width: 800px) { #mast nav { gap:14px; } }
"""


@dataclass
class CachedInput:
    """A private session holds one inversion, shared across edit strengths."""

    key: tuple[str, tuple[int, int], bytes]
    code: Inversion
    reconstruction: Image.Image


@lru_cache(maxsize=2)
def _model(domain: str) -> CLCAE:
    return CLCAE.from_pretrained(domain)


def _choices(domain: str) -> list[tuple[str, str]]:
    return [(NAMES.get(k, k.replace("_", " ").capitalize()), k) for k in DOMAINS[domain]]


def _slider(domain: str, attribute: str) -> dict:
    direction = DOMAINS[domain][attribute]
    if isinstance(direction, InterfaceGAN):
        return {
            "label": "Strength · InterFaceGAN",
            "minimum": -3,
            "maximum": 3,
            "step": 0.1,
            "value": 2,
            "info": "Relative shift in W. Zero leaves W unchanged.",
        }
    limit = max(abs(direction.target), 3)
    return {
        "label": "Target · GANSpace",
        "minimum": -limit,
        "maximum": limit,
        "step": 0.1,
        "value": direction.target,
        "info": f"Absolute coordinate in W+ layers {direction.start}–{direction.end - 1}.",
    }


def _run(image: Image.Image, domain: str, attribute: str, factor: float, cache: CachedInput | None):
    if not isinstance(image, Image.Image):
        raise gr.Error("Upload an image or select an example first.")
    if domain not in DOMAINS or attribute not in DOMAINS[domain]:
        raise gr.Error("Select a direction for this model.")
    image = image.convert("RGB")
    key = (domain, image.size, hashlib.sha256(image.tobytes()).digest())
    try:
        model = _model(domain)
    except FileNotFoundError as exc:
        raise gr.Error(f"Set up the weights with python scripts/download.py {domain}") from exc
    if cache is None or cache.key != key:
        code = model.invert(image)
        cache = CachedInput(key, code, model.reconstruct(code))
    return cache.reconstruction, model.edit(cache.code, attribute, factor), cache


def _preview(cache: CachedInput | None, domain: str, attribute: str, factor: float):
    """Reuse the current inversion on slider release, without uploading the source again."""
    if cache is None or cache.key[0] != domain or attribute not in DOMAINS[domain]:
        return gr.skip()
    return _model(domain).edit(cache.code, attribute, factor)


def _sample(domain: str, index: int) -> Image.Image:
    if not isinstance(index, int) or not 0 <= index < COUNTS[domain]:
        raise gr.Error("Choose one of the examples.")
    with Image.open(SHEETS[domain]) as strip:
        if domain == "car":
            # Opaque input panel of the original paper figure, excluding caption and gap.
            box = (0, 703, 585, 1142)
        else:
            side = strip.height
            box = (index * side, 0, (index + 1) * side, side)
        return strip.crop(box).convert("RGB")


def _gallery(domain: str) -> dict:
    thumbnails = []
    if SHEETS[domain].exists():
        for i in range(COUNTS[domain]):
            image = _sample(domain, i)
            image.thumbnail((200, 200), Image.Resampling.LANCZOS)
            thumbnails.append(image)
    return {
        "value": thumbnails,
        "label": "Try a portrait" if domain == "ffhq" else "Try the car from the paper",
        "columns": COUNTS[domain],
        "height": "auto" if domain == "ffhq" else 146,
        "visible": bool(thumbnails),
    }


def _select_sample(domain: str, event: gr.SelectData):
    return _sample(domain, event.index), None, None, None


def _change_domain(domain: str):
    name = DEFAULTS[domain]
    return (
        gr.update(choices=_choices(domain), value=name),
        gr.update(**_slider(domain, name)),
        TIPS[domain],
        gr.update(**_gallery(domain)),
        None,
        None,
        None,
        None,
    )


def _presentation() -> dict:
    theme = gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="cyan",
        neutral_hue="slate",
        font=["ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
    )
    return {"theme": theme, "css": CSS}


def build_demo() -> gr.Blocks:
    # Gradio 6 moved theming from the Blocks constructor to launch().
    appearance = _presentation() if gr.__version__.startswith("5.") else {}
    with gr.Blocks(
        title="CLCAE · Image editing",
        analytics_enabled=False,
        delete_cache=(3600, 3600),
        **appearance,
    ) as demo:
        gr.HTML(f"""
            <header id="mast">
                <h1><strong>CLCAE</strong>Image editing</h1>
                <nav><small>CVPR 2023</small>
                <a href="{PAPER}" target="_blank" rel="noopener">Paper ↗</a>
                <a href="https://github.com/KumapowerLIU/CLCAE" target="_blank"
                   rel="noopener">Code ↗</a></nav>
            </header>
        """)
        cache = gr.State(time_to_live=600)
        with gr.Row(elem_id="controls"):
            domain = gr.Radio(
                [("Portraits", "ffhq"), ("Cars", "car")],
                label="Model",
                value="ffhq",
                scale=2,
                min_width=240,
            )
            direction = gr.Dropdown(
                _choices("ffhq"),
                label="Direction",
                value=DEFAULTS["ffhq"],
                filterable=False,
                interactive=True,
                scale=2,
                min_width=200,
            )
            factor = gr.Slider(
                **_slider("ffhq", DEFAULTS["ffhq"]), interactive=True, scale=3, min_width=270
            )
        tip = gr.Markdown(TIPS["ffhq"])
        frame = {"height": "clamp(270px, 29vw, 400px)", "type": "pil", "format": "png"}
        with gr.Row():
            image = gr.Image(
                label="01   Original", sources=["upload", "clipboard"], interactive=True, **frame
            )
            base = gr.Image(label="02   Inversion", interactive=False, **frame)
            edited = gr.Image(label="03   Edited", interactive=False, **frame)
        with gr.Row():
            clear = gr.Button("Clear", scale=1)
            apply = gr.Button("Apply edit", variant="primary", scale=3, elem_id="edit-action")
        gr.Markdown("Apply an edit once, then drag and release the slider to compare strengths.")
        samples = gr.Gallery(
            **_gallery("ffhq"),
            format="png",
            rows=1,
            object_fit="contain",
            interactive=False,
            allow_preview=False,
            elem_id="samples",
        )
        images = [image, base, edited, cache]
        domain.input(
            _change_domain, domain, [direction, factor, tip, samples, *images], queue=False
        )
        direction.input(
            lambda d, a: (gr.update(**_slider(d, a)), None),
            [domain, direction],
            [factor, edited],
            queue=False,
        )
        image.input(lambda: (None, None, None), None, [base, edited, cache], queue=False)
        samples.select(_select_sample, domain, images, queue=False)
        clear.click(lambda: (None, None, None, None), None, images, queue=False)
        factor.release(
            _preview,
            [cache, domain, direction, factor],
            edited,
            trigger_mode="always_last",
            concurrency_limit=1,
            concurrency_id="clcae",
            show_progress="minimal",
        )
        apply.click(
            _run,
            [image, domain, direction, factor, cache],
            [base, edited, cache],
            concurrency_limit=1,
            concurrency_id="clcae",
            show_progress_on=[base, edited],
        )
    return demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    appearance = {} if gr.__version__.startswith("5.") else _presentation()
    build_demo().launch(share=False, max_file_size="20mb", **appearance)
