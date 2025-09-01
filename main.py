#!/usr/bin/env python3
# usage:
#   python main.py --ruler path/to/ruler.jpg --towel path/to/towel.jpg \
#       --model mobile_sam.pt --ruler_cm 20
#
# outputs:
#   ruler_mask.png, ruler_overlay.png, towel_mask.png, towel_overlay.png, towel_rect_debug.png
#   prints: pixels-per-cm and towel size in cm

import argparse, math
import cv2
import numpy as np
from ultralytics import SAM

def read_img(path: str):
    im = cv2.imread(path)
    if im is None:
        raise SystemExit(f"Could not read image: {path}")
    return im

def predict_mask(model, img_path, im, use_neg_corners=True):
    """Segment the main object using a positive center point.
       Optionally add negative points at corners to suppress background."""
    H, W = im.shape[:2]
    cx, cy = W // 2, H // 2

    if use_neg_corners:
        points = [[[cx, cy], [10, 10], [W - 10, 10], [10, H - 10], [W - 10, H - 10]]]
        labels = [[1, 0, 0, 0, 0]]
    else:
        points = [cx, cy]
        labels = [1]

    results = model.predict(img_path, points=points, labels=labels)
    r = results[0]
    if r.masks is None:
        raise SystemExit(f"No mask returned for {img_path}")

    masks = r.masks.data
    masks = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
    masks = (masks > 0.5).astype(np.uint8)  # (K,H,W)

    # Prefer mask that contains the center; else largest area
    candidates = [i for i, m in enumerate(masks) if m[cy, cx] == 1]
    mask = masks[candidates[0]] if candidates else masks[masks.sum(axis=(1, 2)).argmax()]
    return mask.astype(bool), r  # (H,W) boolean

def save_mask_and_overlay(im, mask, mask_path, overlay_path):
    cv2.imwrite(mask_path, (mask.astype(np.uint8) * 255))
    overlay = im.copy()
    green = np.array([0, 255, 0], dtype=np.uint8)
    overlay[mask] = (0.5 * im[mask].astype(np.float32) + 0.5 * green.astype(np.float32)).astype(np.uint8)
    edges = cv2.Canny((mask.astype(np.uint8) * 255), 100, 200)
    overlay[edges > 0] = [0, 0, 255]
    cv2.imwrite(overlay_path, overlay)
    return overlay

def min_area_rect_dims(mask: np.ndarray):
    """Return rotated rectangle (L_px>=W_px) and its 4 points."""
    m = (mask.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise SystemExit("No contour found.")
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)           # ((cx,cy), (w,h), angle)
    (w_px, h_px) = rect[1]
    if w_px == 0 or h_px == 0:
        raise SystemExit("Degenerate rectangle (zero size).")
    L_px, W_px = (w_px, h_px) if w_px >= h_px else (h_px, w_px)
    box = cv2.boxPoints(rect).astype(int)
    return L_px, W_px, box

def draw_rect_debug(base_img, box_pts, out_path):
    dbg = base_img.copy()
    cv2.drawContours(dbg, [box_pts], 0, (255, 0, 0), 2)
    cv2.imwrite(out_path, dbg)




def _order_quad_pts(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points of a convex quad as: top-left, top-right, bottom-right, bottom-left.
    pts: (4,2) int/float array
    """
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def crop_rotated_rect(src_bgr: np.ndarray, box_pts: np.ndarray, out_path: str) -> np.ndarray:
    """
    Perspective-crop the region defined by a rotated rectangle (its 4 corner points).
    Saves the cropped image to `out_path` and returns it.
    """
    # Order the box points
    src = _order_quad_pts(box_pts)

    # Compute target rectangle size (width = top edge length, height = left edge length)
    widthA = np.linalg.norm(src[1] - src[0])  # top
    widthB = np.linalg.norm(src[2] - src[3])  # bottom
    heightA = np.linalg.norm(src[3] - src[0]) # left
    heightB = np.linalg.norm(src[2] - src[1]) # right

    W = int(round(max(widthA, widthB)))
    H = int(round(max(heightA, heightB)))

    # Guard against degenerate sizes
    W = max(W, 1)
    H = max(H, 1)

    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(src_bgr, M, (W, H))

    cv2.imwrite(out_path, crop)
    return crop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler", required=True, help="Path to the ruler image (20 cm)")
    ap.add_argument("--towel", required=True, help="Path to the towel image")
    ap.add_argument("--model", default="mobile_sam.pt", help="Path/name of SAM weights")
    ap.add_argument("--ruler_cm", type=float, default=20.0, help="Known ruler length in cm")
    ap.add_argument("--no_neg", action="store_true", help="Disable negative corner points")
    args = ap.parse_args()

    # Load model once
    model = SAM(args.model)

    # RULER 
    ruler_im = read_img(args.ruler)
    ruler_mask, _ = predict_mask(model, args.ruler, ruler_im, use_neg_corners=(not args.no_neg))
    save_mask_and_overlay(ruler_im, ruler_mask, "ruler_mask.png", "ruler_overlay.png")
    R_L_px, R_W_px, R_box = min_area_rect_dims(ruler_mask)
    px_per_cm = R_L_px / args.ruler_cm
    if px_per_cm <= 0:
        raise SystemExit("Invalid px_per_cm computed.")
    print(f"[Ruler] Longer side: {R_L_px:.2f} px ≈ {args.ruler_cm:.2f} cm  →  {px_per_cm:.4f} px/cm")

    # TOWEL
    towel_im = read_img(args.towel)
    towel_mask, _ = predict_mask(model, args.towel, towel_im, use_neg_corners=(not args.no_neg))
    overlay = save_mask_and_overlay(towel_im, towel_mask, "towel_mask.png", "towel_overlay.png")
    T_L_px, T_W_px, T_box = min_area_rect_dims(towel_mask)
    draw_rect_debug(overlay, T_box, "towel_rect_debug.png")

    # NEW: crop the rotated rectangle region from the original towel image
    crop_rotated_rect(towel_im, T_box, "towel_crop.png")

    T_L_cm = T_L_px / px_per_cm
    T_W_cm = T_W_px / px_per_cm
    L_cm, W_cm = (T_L_cm, T_W_cm) if T_L_cm >= T_W_cm else (T_W_cm, T_L_cm)

    print(f"[Towel] Pixel L×W: {T_L_px:.1f} × {T_W_px:.1f} px")
    print(f"[Towel] Estimated size: {L_cm:.1f} cm × {W_cm:.1f} cm")
    print("Wrote ruler_mask.png, ruler_overlay.png, towel_mask.png, towel_overlay.png, towel_rect_debug.png, towel_crop.png")

if __name__ == "__main__":
    main()

