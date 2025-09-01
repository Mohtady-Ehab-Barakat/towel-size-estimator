# app.py
import os
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import SAM
import torch
import torch.nn.functional as F
from transformers import pipeline
from main import *
from paint_faulting import add_paint_fault
from similarity_index import get_device, l2_normalize, pool_embedding
import tempfile
import tempfile
from crop_image import (
    predict_mask as crop_predict_mask,
    min_area_rect_dims as crop_min_area_rect_dims,
    crop_rotated_rect as crop_perspective_crop,
)

_MODEL_CACHE = {}
_EXTRACTOR_CACHE = {}   


def get_model(model_path: str):
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = SAM(model_path)
    return _MODEL_CACHE[model_path]


def get_extractor(model_name: str):
    """
    Cache HF 'image-feature-extraction' pipeline by (model_name, device).
    """
    device = get_device()
    key = (model_name, device)
    if key not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[key] = pipeline(
            task="image-feature-extraction",
            model=model_name,
            device=device
        )
    return _EXTRACTOR_CACHE[key]



def run_estimation(ruler_img, towel_img, model_path, ruler_cm, disable_neg):
    try:
        if ruler_img is None or towel_img is None:
            return "<div style='font-size:40px; font-weight:800; text-align:center'>Please upload both images.</div>"

        ruler_path = ruler_img.name if hasattr(ruler_img, "name") else ruler_img
        towel_path = towel_img.name if hasattr(towel_img, "name") else towel_img

        model = get_model(model_path)

        #  Ruler 
        r_im = read_img(ruler_path)
        r_mask, _ = predict_mask(model, ruler_path, r_im, use_neg_corners=(not disable_neg))
        R_L_px, _, _ = min_area_rect_dims(r_mask)
        px_per_cm = float(R_L_px) / float(ruler_cm)
        if px_per_cm <= 0:
            raise ValueError("Invalid pixels-per-cm computed from ruler.")

        #  Towel 
        t_im = read_img(towel_path)
        t_mask, _ = predict_mask(model, towel_path, t_im, use_neg_corners=(not disable_neg))
        T_L_px, T_W_px, _ = min_area_rect_dims(t_mask)

        T_L_cm = T_L_px / px_per_cm
        T_W_cm = T_W_px / px_per_cm
        L_cm, W_cm = (T_L_cm, T_W_cm) if T_L_cm >= T_W_cm else (T_W_cm, T_L_cm)

        return (
            f"<div style='font-size:56px; font-weight:900; line-height:1.2; text-align:center'>"
            f"{L_cm:.1f} cm × {W_cm:.1f} cm</div>"
        )

    except Exception as e:
        return f"<div style='font-size:32px; color:#b00020; text-align:center'>Error: {e}</div>"



def run_faulting(img, radius, alpha, seed):
    if img is None:
        return None

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    # Normalize controls
    r = None if (radius is None or radius <= 0) else int(radius)
    s = None if (seed is None) else int(seed)
    a = float(alpha) if alpha is not None else 0.55

    out_img = add_paint_fault(img, radius=r, alpha=a, seed=s)
    return out_img



def run_similarity(img_a, img_b, model_name, pool_mode):
    """
    Returns only a big HTML line with the similarity percentage (0..100%).
    """
    try:
        if img_a is None or img_b is None:
            return "<div style='font-size:40px; font-weight:800; text-align:center'>Please upload both images.</div>"

        # Ensure PIL
        if isinstance(img_a, np.ndarray):
            img_a = Image.fromarray(img_a)
        if isinstance(img_b, np.ndarray):
            img_b = Image.fromarray(img_b)

        extractor = get_extractor(model_name)

        # HF pipeline returns Python lists; convert to torch.tensor
        raw_a = torch.tensor(extractor(img_a))
        raw_b = torch.tensor(extractor(img_b))

        # Pool to 1D vectors
        feat_a = pool_embedding(raw_a, mode=pool_mode).float()
        feat_b = pool_embedding(raw_b, mode=pool_mode).float()

        # L2-normalize
        feat_a = l2_normalize(feat_a)
        feat_b = l2_normalize(feat_b)

        # Cosine similarity [0, 1] percentage
        sim = F.cosine_similarity(feat_a.unsqueeze(0), feat_b.unsqueeze(0)).item()
        sim_01 = 0.5 * (sim + 1.0)
        sim_pct = sim_01 * 100.0

        return (
            f"<div style='font-size:56px; font-weight:900; line-height:1.2; text-align:center'>"
            f"{sim_pct:.2f}%</div>"
        )

    except Exception as e:
        return f"<div style='font-size:32px; color:#b00020; text-align:center'>Error: {e}</div>"

def run_crop_sam(img_path, model_path, disable_neg):
    """
    Uses crop_image.py's SAM-based segmentation to perspective-crop the main object.
    - img_path: path from gr.Image(type="filepath")
    - model_path: SAM weights path/name
    - disable_neg: whether to disable negative corner points
    Returns: cropped image (RGB numpy array) suitable for gr.Image
    """
    try:
        if img_path is None:
            return None

        # Load (cached) SAM
        model = get_model(model_path)

        # Read image (BGR)
        im_bgr = read_img(img_path)

        # Predict mask with your crop_image.py logic
        mask, _ = crop_predict_mask(
            model=model,
            img_path=img_path,
            im=im_bgr,
            use_neg_corners=(not disable_neg)
        )

        # Get min-area-rect box (4 pts) and crop via perspective
        _, _, box = crop_min_area_rect_dims(mask)
        tmp_out = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name
        crop_bgr = crop_perspective_crop(im_bgr, box, tmp_out)

        # Convert to RGB for display
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return crop_rgb

    except Exception as e:
        return f"<div style='font-size:32px; color:#b00020; text-align:center'>Error: {e}</div>"


def build_ui():
    with gr.Blocks(title="Towels") as demo:
        #  Tab 1 — Towel Size Estimator
        with gr.Tab("Towel Size Estimator"):
            gr.Markdown("## Upload ruler & towel images to estimate towel size")

            with gr.Row():
                ruler_img = gr.Image(label="Ruler Image (default 20 cm)", type="filepath")
                towel_img = gr.Image(label="Towel Image", type="filepath")

            with gr.Row():
                model_path = gr.Textbox(value="mobile_sam.pt", label="Model Weights (path or name)")
                ruler_cm = gr.Number(value=20.0, label="Ruler length in cm")
                disable_neg = gr.Checkbox(label="Disable negative corner points", value=False)

            run_btn = gr.Button("Estimate Size", variant="primary")
            size_big = gr.HTML()

            run_btn.click(
                fn=run_estimation,
                inputs=[ruler_img, towel_img, model_path, ruler_cm, disable_neg],
                outputs=[size_big]
            )

        #  Tab 2 — Object Cropper
        with gr.Tab("Object Cropper (SAM)"):
            gr.Markdown("## Upload an image to auto-crop the main object (SAM + min-area rect + perspective)")

            with gr.Row():
                crop_img = gr.Image(label="Input Image", type="filepath")
                crop_model_path = gr.Textbox(value="mobile_sam.pt", label="Model Weights (path or name)")
                crop_disable_neg = gr.Checkbox(label="Disable negative corner points", value=False)

            crop_btn = gr.Button("Crop Object", variant="primary")
            crop_out = gr.Image(label="Cropped Output")

            crop_btn.click(
                fn=run_crop_sam,
                inputs=[crop_img, crop_model_path, crop_disable_neg],
                outputs=[crop_out]
            )

        #  Tab 3 — Paint Fault 
        with gr.Tab("Paint Fault Generator"):
            gr.Markdown("## Upload an image to add a random paint fault (yellow spot)")

            input_img = gr.Image(label="Input Image", type="pil")
            radius = gr.Slider(minimum=0, maximum=200, value=0, step=1, label="Fault Radius (0 = auto)")
            alpha = gr.Slider(minimum=0.0, maximum=1.0, value=0.55, step=0.05, label="Fault Opacity")
            seed = gr.Number(value=None, label="Random Seed (optional)", precision=0)

            run_fault_btn = gr.Button("Add Fault", variant="primary")
            output_img = gr.Image(label="Faulty Image")

            run_fault_btn.click(
                fn=run_faulting,
                inputs=[input_img, radius, alpha, seed],
                outputs=[output_img]
            )

        #  Tab 4 — Similarity 
        with gr.Tab("Image Similarity (%)"):
            gr.Markdown("## Upload two images to compute visual similarity (output shows only the percentage)")
            with gr.Row():
                img_a = gr.Image(label="Image A", type="pil")
                img_b = gr.Image(label="Image B", type="pil")

            with gr.Row():
                model_name = gr.Textbox(
                    value="google/vit-base-patch16-224",
                    label="Backbone model (HF)",
                    info="Any vision model supported by Hugging Face image-feature-extraction pipeline"
                )
                pool_mode = gr.Radio(
                    choices=["cls", "mean"],
                    value="cls",
                    label="Pooling mode"
                )

            sim_btn = gr.Button("Compute Similarity", variant="primary")
            sim_out = gr.HTML()

            sim_btn.click(
                fn=run_similarity,
                inputs=[img_a, img_b, model_name, pool_mode],
                outputs=[sim_out]
            )

    return demo



if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=True)
