
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torchvision import transforms

from src.xray.model import XrayCNN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts/xray/xray_model.pth"

DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def load_xray_model():
    model = XrayCNN().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def predict_xray(image, model):
    tensor = transform(image.convert("RGB"))
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    predicted_class = int(probabilities.argmax().item())

    return {
        "prediction": ["Normal", "Pneumonia"][predicted_class],
        "confidence": round(
            probabilities[predicted_class].item() * 100, 2
        ),
        "probabilities": probabilities.tolist()
    }


def generate_gradcam(model, image):
    model.eval()
    model.zero_grad(set_to_none=True)

    captured = {}

    def save_activation(module, inputs, output):
        output.retain_grad()
        captured["activation"] = output

    # Register hook only for Grad-CAM
    handle = model.features[6].register_forward_hook(
        save_activation
    )

    try:
        tensor = transform(image.convert("RGB"))
        tensor = tensor.unsqueeze(0).to(DEVICE)

        output = model(tensor)
        predicted_class = int(output.argmax(dim=1).item())

        output[0, predicted_class].backward()

        activation = captured["activation"]
        gradients = activation.grad

        weights = gradients.mean(
            dim=(2, 3), keepdim=True
        )

        cam = torch.relu(
            (weights * activation).sum(dim=1, keepdim=True)
        )

        cam = F.interpolate(
            cam,
            size=(28, 28),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam

    finally:
        handle.remove()

