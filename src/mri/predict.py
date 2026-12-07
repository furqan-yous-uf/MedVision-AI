
import h5py
import numpy as np
import torch
from pathlib import Path

from .model import UNet


def load_mri_model(checkpoint_path, device=None):

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = UNet(
        in_channels=4,
        num_classes=4,
        base_channels=16
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, device


def predict_h5(model, file_path, device):

    file_path = Path(file_path)

    with h5py.File(file_path, "r") as file:

        image = file["image"][:]

        target = None

        if "mask" in file:
            mask = file["mask"][:]

            target = np.zeros(
                mask.shape[:2],
                dtype=np.uint8
            )

            for channel in range(3):
                target[mask[:, :, channel] == 1] = channel + 1

    # Same channel arrangement as training
    image_tensor = np.transpose(
        image, (2, 0, 1)
    ).copy()

    image_tensor = torch.from_numpy(
        image_tensor.astype(np.float32)
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        logits = model(image_tensor)

        probabilities = torch.softmax(
            logits, dim=1
        )

        prediction = torch.argmax(
            probabilities, dim=1
        )

    prediction = prediction[0].cpu().numpy()

    probabilities = probabilities[0].cpu().numpy()

    return {
        "image": image,
        "prediction": prediction,
        "probabilities": probabilities,
        "target": target
    }
