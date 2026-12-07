
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "mri" / "brats_unet.pth"

DEVICE = torch.device("cpu")
SIZE = 256


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True)
    )


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_cls=2, base=32):
        super().__init__()

        c = [base, base*2, base*4, base*8, base*16]

        self.enc = nn.ModuleList(
            [block(in_ch, c[0])] +
            [block(c[i], c[i+1]) for i in range(4)]
        )

        self.up = nn.ModuleList([
            nn.ConvTranspose2d(c[i+1], c[i], 2, stride=2)
            for i in range(4)
        ])

        self.dec = nn.ModuleList([
            block(c[i]*2, c[i]) for i in range(4)
        ])

        self.head = nn.Conv2d(c[0], n_cls, 1)

    def forward(self, x):
        skips = []

        for i, layer in enumerate(self.enc):
            x = layer(x)

            if i < 4:
                skips.append(x)
                x = F.max_pool2d(x, 2)

        for i in reversed(range(4)):
            x = self.up[i](x)
            x = self.dec[i](
                torch.cat([x, skips[i]], dim=1)
            )

        return self.head(x)


def load_single_mri_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = UNet(
        checkpoint["in_ch"],
        checkpoint["n_cls"],
        checkpoint["base"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


def segment_single_mri(model, uploaded_file):
    image = Image.open(uploaded_file).convert("L")
    original_size = image.size

    # Match the training input dimensions.
    image = image.resize((240, 240), Image.Resampling.BILINEAR)
    arr = np.array(image).astype(np.float32)

    arr = np.pad(arr, 8)
    arr = arr / 255.0

    foreground = arr > 0.05

    if foreground.sum() > 10:
        arr = (
            arr - arr[foreground].mean()
        ) / (arr[foreground].std() + 1e-6)

        arr[~foreground] = 0

    tensor = torch.from_numpy(arr).float()
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)
        probability = probabilities[0, 1].cpu().numpy()

    probability = probability[8:248, 8:248]

    mask = probability > 0.5

    mask_image = Image.fromarray(
        (mask * 255).astype(np.uint8)
    ).resize(original_size, Image.Resampling.NEAREST)

    original = Image.open(uploaded_file).convert("RGB")
    original_array = np.array(original).astype(np.float32)

    mask_array = np.array(mask_image) > 127

    overlay = original_array.copy()
    overlay[mask_array] = (
        0.55 * original_array[mask_array]
        + 0.45 * np.array([255, 0, 0])
    )

    return {
        "original": original,
        "mask": mask_image,
        "overlay": Image.fromarray(overlay.astype(np.uint8)),
        "tumor_pixels": int(mask_array.sum()),
        "tumor_percentage": float(mask_array.mean() * 100)
    }
