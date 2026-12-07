
import os
import torch
import numpy as np

from .model import CT3DCNN

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "artifacts", "ct", "ct_model.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CT3DCNN().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)

model.eval()

CLASS_NAMES = ["Non-Nodule", "Nodule"]

def predict_ct(volume):
    volume = np.asarray(volume, dtype=np.float32)

    if volume.shape != (28, 28, 28):
        raise ValueError("CT volume must have shape (28, 28, 28)")

    # Match the training-time input scaling
    volume = volume / 255.0

    tensor = torch.from_numpy(volume)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = int(probabilities.argmax().item())

    return {
        "prediction": CLASS_NAMES[predicted_class],
        "class_id": predicted_class,
        "confidence": round(
            probabilities[predicted_class].item() * 100, 2
        )
    }
