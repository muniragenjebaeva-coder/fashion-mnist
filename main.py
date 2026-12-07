from pathlib import Path
import io, json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

BASE = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE / "model"
METRICS_PATH = MODEL_DIR / "metrics.json"
WEIGHTS_PATH = MODEL_DIR / "fashion_cnn.pth"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*7*7, 128), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.net(x)

app = FastAPI(title="FashionMind API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)
device = torch.device("cpu")
model = FashionCNN()
model_ready = False
if WEIGHTS_PATH.exists():
    try:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
        model.eval()
        model_ready = True
    except Exception:
        model_ready = False

def preprocess_image(image: Image.Image):
    image = ImageOps.grayscale(image)
    arr = np.asarray(image).astype(np.uint8)
    # White strokes on a dark canvas become bright foreground pixels.
    mask = arr > 18
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Canvas is empty")
    x0, x1, y0, y1 = xs.min(), xs.max()+1, ys.min(), ys.max()+1
    crop = Image.fromarray(arr[y0:y1, x0:x1], mode="L")
    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28-crop.width)//2, (28-crop.height)//2))
    tensor = torch.from_numpy(np.asarray(canvas).copy()).float().unsqueeze(0).unsqueeze(0) / 255.0
    return tensor, canvas

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_ready, "device": str(device)}

@app.get("/model-info")
def model_info():
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return {
        "architecture": "2 convolution blocks (16, 32 filters) + dense classifier",
        "input_shape": [1, 28, 28],
        "class_names": CLASSES,
        "model_loaded": model_ready,
        "test_accuracy": metrics.get("test_accuracy"),
        "test_loss": metrics.get("test_loss"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1_score": metrics.get("f1_score")
    }

@app.get("/model-metrics")
def model_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(503, "Model metrics are not available")
    return json.loads(METRICS_PATH.read_text())

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model_ready:
        raise HTTPException(503, "Model is not loaded")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image")
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        tensor, processed = preprocess_image(image)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        raise HTTPException(400, "Invalid image")
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    order = np.argsort(probs)[::-1]
    predicted = int(order[0])
    return {
        "predicted_class": predicted,
        "predicted_label": CLASSES[predicted],
        "confidence": float(probs[predicted]),
        "probabilities": [{"class_id": i, "label": CLASSES[i], "probability": float(probs[i])} for i in range(10)],
        "top_3": [{"class_id": int(i), "label": CLASSES[int(i)], "probability": float(probs[i])} for i in order[:3]],
        "processed_image": "data:image/png;base64," + __import__("base64").b64encode(
            (lambda b: (processed.save(b, format="PNG"), b.getvalue())[1])(io.BytesIO())
        ).decode("ascii")
    }
