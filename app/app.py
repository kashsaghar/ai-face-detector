import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

from src.config import CNN_IMG_SIZE, MODELS_DIR, TL_IMG_SIZE
from src.gradcam import make_gradcam_overlay

MODEL_SPECS = {
    "cnn": {
        "path": os.path.join(MODELS_DIR, "cnn_best.keras"),
        "img_size": CNN_IMG_SIZE,
        "display_name": "Custom CNN",
    },
    "mobilenet": {
        "path": os.path.join(MODELS_DIR, "mobilenet_best.keras"),
        "img_size": TL_IMG_SIZE,
        "display_name": "MobileNetV2 (fine-tuned)",
    },
}

MODELS = {}
for name, spec in MODEL_SPECS.items():
    if os.path.exists(spec["path"]):
        MODELS[name] = tf.keras.models.load_model(spec["path"])

if not MODELS:
    raise FileNotFoundError(
        "No trained model found in models/. Train a model first "
        "(python -m src.train --model cnn|mobilenet) or download the "
        "Colab-trained .keras files into models/."
    )

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "examples")

DESCRIPTION = (
    "Upload a face photo to compare the custom CNN and the fine-tuned MobileNetV2 "
    "side by side, with Grad-CAM explanations of which regions each model focused on.\n\n"
    "Trained on StyleGAN faces; works best on front-facing face photos."
)


def _predict_one(name, image):
    model = MODELS[name]
    img_size = MODEL_SPECS[name]["img_size"]
    img = cv2.resize(image, img_size).astype(np.float32)
    prob_real = float(model.predict(np.expand_dims(img, 0), verbose=0)[0, 0])
    labels = {"Real": prob_real, "AI-Generated": 1 - prob_real}
    _, overlay = make_gradcam_overlay(model, img)
    return labels, overlay


def predict(image):
    if image is None:
        return None, None, None, None

    outputs = []
    for name in ("cnn", "mobilenet"):
        if name in MODELS:
            outputs.extend(_predict_one(name, image))
        else:
            outputs.extend([None, None])
    return outputs


def build_examples():
    if not os.path.isdir(EXAMPLES_DIR):
        return []
    return [
        os.path.join(EXAMPLES_DIR, f)
        for f in sorted(os.listdir(EXAMPLES_DIR))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]


with gr.Blocks(title="Real vs AI-Generated Face Detection") as demo:
    gr.Markdown("# Real vs AI-Generated Face Detection")
    gr.Markdown(DESCRIPTION)

    image_input = gr.Image(label="Upload a face image")
    run_btn = gr.Button("Compare models", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown(f"### {MODEL_SPECS['cnn']['display_name']}")
            cnn_label = gr.Label(label="Prediction")
            cnn_gradcam = gr.Image(label="Grad-CAM overlay")
        with gr.Column():
            gr.Markdown(f"### {MODEL_SPECS['mobilenet']['display_name']}")
            mobilenet_label = gr.Label(label="Prediction")
            mobilenet_gradcam = gr.Image(label="Grad-CAM overlay")

    outputs = [cnn_label, cnn_gradcam, mobilenet_label, mobilenet_gradcam]
    run_btn.click(fn=predict, inputs=image_input, outputs=outputs)
    image_input.change(fn=predict, inputs=image_input, outputs=outputs)

    examples = build_examples()
    if examples:
        gr.Examples(examples=examples, inputs=image_input)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(share=share, server_name="0.0.0.0", server_port=port)
