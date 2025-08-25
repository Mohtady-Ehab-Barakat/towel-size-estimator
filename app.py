# app.py
import os
import cv2
import gradio as gr
import numpy as np
from ultralytics import SAM

from main import *

_MODEL_CACHE = {}

def get_model(model_path: str):
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = SAM(model_path)
    return _MODEL_CACHE[model_path]

def run_estimation(ruler_img, towel_img, model_path, ruler_cm, disable_neg):
    try:
        if ruler_img is None or towel_img is None:
            return (
                "<div style='font-size:40px; font-weight:800; text-align:center'>Please upload both images.</div>",
                "Please upload both images.",
                None, None, None
            )

        ruler_path = ruler_img.name if hasattr(ruler_img, "name") else ruler_img
        towel_path = towel_img.name if hasattr(towel_img, "name") else towel_img

        model = get_model(model_path)

        # --- Ruler ---
        r_im = read_img(ruler_path)
        r_mask, _ = predict_mask(model, ruler_path, r_im, use_neg_corners=(not disable_neg))
        r_overlay = save_mask_and_overlay(r_im, r_mask, "ruler_mask.png", "ruler_overlay.png")
        R_L_px, _, _ = min_area_rect_dims(r_mask)
        px_per_cm = float(R_L_px) / float(ruler_cm)
        if px_per_cm <= 0:
            raise ValueError("Invalid pixels-per-cm computed from ruler.")

        # --- Towel ---
        t_im = read_img(towel_path)
        t_mask, _ = predict_mask(model, towel_path, t_im, use_neg_corners=(not disable_neg))
        t_overlay = save_mask_and_overlay(t_im, t_mask, "towel_mask.png", "towel_overlay.png")
        T_L_px, T_W_px, T_box = min_area_rect_dims(t_mask)
        draw_rect_debug(t_overlay, T_box, "towel_rect_debug.png")

        T_L_cm = T_L_px / px_per_cm
        T_W_cm = T_W_px / px_per_cm
        L_cm, W_cm = (T_L_cm, T_W_cm) if T_L_cm >= T_W_cm else (T_W_cm, T_L_cm)

        # Big line only for towel size
        big_line = (
            f"<div style='font-size:56px; font-weight:900; line-height:1.2; "
            f"text-align:center'> {L_cm:.1f} cm × {W_cm:.1f} cm</div>"
        )

        summary = (
            f"[Ruler] Longer side: {R_L_px:.1f} px ≈ {float(ruler_cm):.1f} cm → {px_per_cm:.4f} px/cm\n"
            f"[Towel] Pixel L×W: {T_L_px:.1f} × {T_W_px:.1f} px\n"
            f"[Towel] Estimated size: {L_cm:.1f} cm × {W_cm:.1f} cm\n"
            "Files saved: ruler_mask.png, ruler_overlay.png, towel_mask.png, "
            "towel_overlay.png, towel_rect_debug.png"
        )

        def bgr_to_rgb(img):
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None

        debug_img = None
        if os.path.exists("towel_rect_debug.png"):
            dbg = cv2.imread("towel_rect_debug.png")
            if dbg is not None:
                debug_img = cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB)

        return big_line, summary, bgr_to_rgb(r_overlay), bgr_to_rgb(t_overlay), debug_img

    except Exception as e:
        err_big = f"<div style='font-size:32px; color:#b00020; text-align:center'>Error: {e}</div>"
        err_text = f"Error: {e}"
        return (err_big, err_text, None, None, None)

def build_ui():
    with gr.Blocks(title="Towel Size Estimator") as demo:
        gr.Markdown("# Towel Size Estimator\nUpload a ruler photo and a towel photo, then click **Estimate Size**.")

        # Inputs first
        with gr.Row():
            ruler_img = gr.Image(label="Ruler Image (shows known length, default 20 cm)", type="filepath")
            towel_img = gr.Image(label="Towel Image", type="filepath")

        with gr.Row():
            model_path = gr.Textbox(value="mobile_sam.pt", label="Model Weights (path or name)")
            ruler_cm = gr.Number(value=20.0, label="Ruler length in cm")
            disable_neg = gr.Checkbox(label="Disable negative corner points", value=False)

        run_btn = gr.Button("Estimate Size", variant="primary")

        # >>> Big towel size appears here, just below inputs
        size_big = gr.HTML()

        # Outputs section below
        summary = gr.Textbox(label="Results", lines=6)
        r_overlay_out = gr.Image(label="Ruler Overlay")
        t_overlay_out = gr.Image(label="Towel Overlay")
        t_debug_out = gr.Image(label="Towel Rectangle (Debug)")

        run_btn.click(
            fn=run_estimation,
            inputs=[ruler_img, towel_img, model_path, ruler_cm, disable_neg],
            outputs=[size_big, summary, r_overlay_out, t_overlay_out, t_debug_out]
        )

    return demo

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=True)
