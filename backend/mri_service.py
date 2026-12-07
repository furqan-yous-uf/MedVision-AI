
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from src.mri.predict import load_mri_model, predict_h5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts/mri/best_mri_unet.pth"

DEVICE = torch.device("cpu")


def load_mri_segmentation_model():
    model, device = load_mri_model(
        MODEL_PATH,
        device=DEVICE
    )
    return model, device


def segment_mri(model, h5_path, device):

    result = predict_h5(model, h5_path, device)

    image = result["image"]
    prediction = result["prediction"]

    # Display the first MRI channel (FLAIR in BraTS data)
    original = image[:, :, 0]

    original = original.astype(np.float32)
    original = (
        (original - original.min())
        / (original.max() - original.min() + 1e-8)
        * 255
    ).astype(np.uint8)

    original_image = Image.fromarray(original)

    # Convert class predictions into a colored mask
    colors = np.array([
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
    ], dtype=np.uint8)

    mask_array = colors[prediction]
    mask_image = Image.fromarray(mask_array)

    # Create overlay
    original_rgb = np.array(
        original_image.convert("RGB")
    )

    overlay = original_rgb.copy()

    selected = prediction > 0

    overlay[selected] = (
        0.5 * original_rgb[selected]
        + 0.5 * mask_array[selected]
    ).astype(np.uint8)

    overlay_image = Image.fromarray(overlay)

    return {
        "original": original_image,
        "mask": mask_image,
        "overlay": overlay_image,
        "prediction": prediction,
        "probabilities": result["probabilities"]
    }


def segment_mri_images(model, t1_file, t1ce_file, t2_file, flair_file, device):
    import numpy as np
    import torch
    from PIL import Image

    def prepare_image(uploaded_file):
        img = Image.open(uploaded_file).convert("L")
        img = img.resize((240, 240))

        arr = np.asarray(img, dtype=np.float32)

        # Approximate per-image normalization for exported 2D images
        nonzero = arr > 0
        if np.any(nonzero):
            mean = arr[nonzero].mean()
            std = arr[nonzero].std()
            if std > 1e-8:
                arr[nonzero] = (arr[nonzero] - mean) / std

        return arr

    # Exact model channel order
    channels = [
        prepare_image(t1_file),
        prepare_image(t1ce_file),
        prepare_image(t2_file),
        prepare_image(flair_file)
    ]

    image = np.stack(channels, axis=0)
    tensor = torch.from_numpy(image).unsqueeze(0).float().to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1)[0].cpu().numpy()

    original = channels[3]
    original = original - original.min()
    original = original / (original.max() + 1e-8) * 255
    original_image = Image.fromarray(original.astype(np.uint8))

    colors = np.array([
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
    ], dtype=np.uint8)

    mask_array = colors[prediction]
    mask_image = Image.fromarray(mask_array)

    original_rgb = np.array(original_image.convert("RGB"))
    overlay = original_rgb.copy()
    selected = prediction > 0
    overlay[selected] = (
        0.5 * original_rgb[selected] +
        0.5 * mask_array[selected]
    ).astype(np.uint8)

    return {
        "original": original_image,
        "mask": mask_image,
        "overlay": Image.fromarray(overlay),
        "prediction": prediction,
        "probabilities": probabilities[0].cpu().numpy()
    }
