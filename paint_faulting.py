from PIL import Image, ImageDraw
import random
from typing import Union

def add_paint_fault(
    img: Union[str, Image.Image],
    radius: int | None = None,
    alpha: float = 0.55,
    color=(255, 230, 0),   # warm yellow
    seed: int | None = None,
) -> Image.Image:
    """
    Add a small semi-transparent yellow circle at a random location.
    
    Args:
        img: Path to an image or a PIL Image.
        radius: Circle radius in pixels. If None, picks ~2–6% of the min dimension.
        alpha: Opacity of the circle (0..1).
        color: RGB color of the 'paint fault'.
        seed: Optional RNG seed for reproducibility.

    Returns:
        PIL.Image.Image with the overlay applied.
    """
    # Load and normalize base image to RGBA
    base = Image.open(img) if isinstance(img, str) else img
    base_rgba = base.convert("RGBA")
    w, h = base_rgba.size

    # Choose radius if not given (small spot relative to image size)
    if radius is None:
        rmin = max(2, int(min(w, h) * 0.02))
        rmax = max(rmin + 1, int(min(w, h) * 0.06))
        if seed is not None:
            random.seed(seed)
        radius = random.randint(rmin, rmax)

    # Pick a random center, keeping the whole circle inside the image
    if seed is not None:
        random.seed(seed + 1)
    cx = random.randint(radius, w - radius)
    cy = random.randint(radius, h - radius)

    # Build the overlay with an RGBA ellipse
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    a = max(0, min(255, int(alpha * 255)))
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                 fill=(color[0], color[1], color[2], a))

    # Composite and return (keep original mode where possible)
    out = Image.alpha_composite(base_rgba, overlay)
    return out.convert(base.mode)

if __name__=="__main__":
    out_img = add_paint_fault("towel_crop.png", alpha=0.6, seed=42)
    out_img.save("towel_with_fault.png")
