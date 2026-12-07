"""
LiTS V2 liver-tumour segmentation service for MedVision AI.

Expected checkpoint:
    artifacts/ct/liver_unet_v2.pth

Model architecture and preprocessing must match the Kaggle V2 training run:
    segmentation_models_pytorch.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1,
    )
Input is a pre-windowed axial abdominal CT slice saved as PNG/JPG.
"""
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = BASE_DIR / "artifacts" / "ct" / "liver_unet_v2.pth"
IMAGE_SIZE = 256
THRESHOLD = 0.5


def load_lits_model():
    """Load the LiTS V2 model on CPU for local Streamlit inference."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"LiTS V2 checkpoint not found: {CHECKPOINT_PATH}. "
            "Place liver_unet_v2.pth in artifacts/ct/."
        )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    state = checkpoint["state"] if isinstance(checkpoint, dict) and "state" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to("cpu")
    model.eval()
    return model


@torch.inference_mode()
def segment_lits_ct(image: Image.Image, model, threshold: float = THRESHOLD):
    """
    Segment a single pre-windowed CT slice.

    Returns:
        mask_image: binary L-mode PIL image at original resolution
        overlay_image: RGB PIL image with predicted tumour region in red
        probability_original: float32 probability map at original resolution
        stats: dictionary with predicted pixel count and image-area percentage
    """
    original = image.convert("L")
    original_array = np.asarray(original, dtype=np.uint8)
    width, height = original.size

    resized = original.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5

    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).float()
    logits = model(tensor)
    probability = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)

    # Resize probabilities while still floating-point; threshold only afterwards.
    probability_image = Image.fromarray(probability, mode="F")
    probability_original = np.asarray(
        probability_image.resize(
            (width, height),
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    )

    binary = probability_original >= float(threshold)
    mask_array = (binary.astype(np.uint8) * 255)
    mask_image = Image.fromarray(mask_array, mode="L")

    overlay = np.stack([original_array] * 3, axis=-1)
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    overlay[binary] = (
        0.5 * overlay[binary].astype(np.float32)
        + 0.5 * red[binary].astype(np.float32)
    ).astype(np.uint8)
    overlay_image = Image.fromarray(overlay, mode="RGB")

    predicted_pixels = int(binary.sum())
    total_pixels = int(binary.size)
    stats = {
        "predicted_pixels": predicted_pixels,
        "area_percent": (predicted_pixels / total_pixels * 100.0) if total_pixels else 0.0,
        "threshold": float(threshold),
    }
    return mask_image, overlay_image, probability_original, stats
