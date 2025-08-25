# Towel Size Estimator

This project provides a tool to estimate the physical size of a towel (or other rectangular object) from images. It leverages [Ultralytics SAM](https://docs.ultralytics.com/models/sam/) for segmentation and uses a reference ruler with known length to compute real-world dimensions.

The repository includes:

- A **CLI script** (`main.py`) for direct use from the terminal.
- A **Gradio web app** (`app.py`) for an interactive interface in the browser.
- Sample output files such as masks, overlays, and debug visualizations.

---

## Features

- Automatic segmentation of ruler and towel using SAM.
- Computes pixels-per-centimeter from a ruler image of known length.
- Estimates towel size (length × width in cm).
- Saves masks, overlays, and debug images for inspection.
- Offers both command-line and web interface options.

---

## Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/yourusername/towel-size-estimator.git
cd towel-size-estimator
pip install -r requirements.txt
```

> Note: The project uses `ultralytics` (for SAM), `opencv-python`, `numpy`, and `gradio`.

---

## Usage (Command Line)

Run the main script with a ruler image and a towel image:

```bash
python main.py --ruler path/to/ruler.jpg --towel path/to/towel.jpg \
    --model mobile_sam.pt --ruler_cm 20
```

### Arguments
- `--ruler`: Path to the ruler image.
- `--towel`: Path to the towel image.
- `--model`: Path or name of SAM model weights (default: `mobile_sam.pt`).
- `--ruler_cm`: Known physical length of the ruler in centimeters (default: `20.0`).
- `--no_neg`: Disable negative corner points when segmenting (optional).

### Outputs
The script generates:
- `ruler_mask.png`
- `ruler_overlay.png`
- `towel_mask.png`
- `towel_overlay.png`
- `towel_rect_debug.png`

It also prints the estimated towel dimensions in centimeters.

---

## Usage (Web App)

Run the Gradio interface:

```bash
python app.py
```

This launches a local web server with a browser-based interface where you can upload images, configure parameters, and view results interactively.

---

## Example Workflow

1. Take a photo of a ruler (with a known physical length) and the towel.
2. Run the script or upload both images in the Gradio interface.
3. Obtain:
   - Pixels-per-cm ratio from the ruler.
   - Estimated towel dimensions.
   - Visual outputs for verification.

---

## Project Structure

```
.
├── main.py            # Command-line tool
├── app.py             # Gradio web interface
├── requirements.txt   # Dependencies
└── README.md          # Project documentation
```

---

## Notes

- Ensure your ruler image is clear, with minimal background interference.
- For best results, place the towel on a contrasting background.
- The model (`mobile_sam.pt`) should be available in your working directory or accessible by Ultralytics.

---

## License

This project is released under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) License. See [LICENSE](LICENSE) for details.
