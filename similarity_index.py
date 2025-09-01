import argparse
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import pipeline

def get_device():
    if torch.cuda.is_available():
        return 0  # CUDA device index for HF pipeline
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # HF pipeline often prefers -1 (CPU) over "mps"; we'll keep CPU here for stability
        return -1
    return -1  # CPU

def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

def pool_embedding(feat: torch.Tensor, mode: str = "cls") -> torch.Tensor:
    """
    Accepts outputs from HF image-feature-extraction pipeline:
      - 1D: already pooled [hidden]
      - 2D: [seq_len, hidden] -> pool to [hidden]
      - 3D: [batch, seq_len, hidden] -> pool to [hidden] (assumes batch=1)
    mode: 'cls' uses first token; 'mean' averages all tokens.
    """
    if feat.ndim == 3:
        # [B, S, H] -> strip batch dim if 1
        if feat.size(0) != 1:
            raise ValueError(f"Expected batch size 1, got {feat.size(0)}")
        feat = feat.squeeze(0)  # [S, H]

    if feat.ndim == 2:
        if mode == "cls":
            feat = feat[0]         # first token
        elif mode == "mean":
            feat = feat.mean(dim=0)
        else:
            raise ValueError(f"Unknown pooling mode: {mode}")
    elif feat.ndim != 1:
        raise ValueError(f"Unexpected embedding ndim={feat.ndim}")

    return feat

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_a", type=str, required=True)
    parser.add_argument("--image_b", type=str, required=True)
    parser.add_argument("--model", type=str, default="google/vit-base-patch16-224",
                        help="Vision backbone for the image-feature-extraction pipeline")
    parser.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"],
                        help="How to pool token embeddings into a single vector")
    args = parser.parse_args()

    device = get_device()
    extractor = pipeline(
        task="image-feature-extraction",
        model=args.model,
        device=device
    )

    img_a = Image.open(args.image_a).convert("RGB")
    img_b = Image.open(args.image_b).convert("RGB")

    # Pipeline returns Python lists; convert to torch tensors
    raw_a = torch.tensor(extractor(img_a))
    raw_b = torch.tensor(extractor(img_b))

    # Pool to 1D vectors
    feat_a = pool_embedding(raw_a, mode=args.pool).float()
    feat_b = pool_embedding(raw_b, mode=args.pool).float()

    # L2-normalize
    feat_a = l2_normalize(feat_a)
    feat_b = l2_normalize(feat_b)

    # Cosine similarity
    sim = F.cosine_similarity(feat_a.unsqueeze(0), feat_b.unsqueeze(0)).item()
    sim_01 = 0.5 * (sim + 1.0)

    print(f"Cosine similarity [-1..1]: {sim:.4f}")
    print(f"Normalized similarity  [0..1]: {sim_01:.4f}")
    print(f"Similarity percentage [0..100%]: {sim_01*100:.2f}%")

if __name__ == "__main__":
    main()
