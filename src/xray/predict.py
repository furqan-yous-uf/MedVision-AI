
import os
import torch
from PIL import Image
from torchvision import transforms

from .model import XrayCNN

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "artifacts", "xray", "xray_model.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

model = XrayCNN().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)
model.eval()

CLASS_NAMES = ["Normal", "Pneumonia"]

def predict_xray(image_path):
    image = Image.open(image_path).convert("RGB")
    image = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = int(probabilities.argmax().item())

    return {
        "prediction": CLASS_NAMES[predicted_class],
        "class_id": predicted_class,
        "confidence": round(
            probabilities[predicted_class].item() * 100, 2
        )
    }
