import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.xray_service import load_xray_model, predict_xray

print("Loading model...")
model = load_xray_model()

# Create a sample image for a basic inference test
sample = Image.new("RGB", (224, 224), color="gray")

print("Running prediction...")
result = predict_xray(sample, model)

print("\nPrediction Result:")
print(result)
