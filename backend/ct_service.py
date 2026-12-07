
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms

from src.ct.model import CTUNet2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts/ct/ct2d_unet.pth"

DEVICE = torch.device("cpu")
IMAGE_SIZE = 256

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


def load_ct_segmentation_model():
    model = CTUNet2D().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()

    return model


def segment_ct(image, model):
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)
        probability = torch.sigmoid(output)[0, 0].cpu().numpy()

    mask = (probability > 0.5).astype(np.uint8) * 255
    print("Probability min:", probability.min())
    print("Probability max:", probability.max())
    print("Probability mean:", probability.mean())
    print("Foreground pixels:", np.count_nonzero(probability > 0.5))
    
    return Image.fromarray(mask), probability
