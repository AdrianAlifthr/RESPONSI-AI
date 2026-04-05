from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps
from pydantic import BaseModel
from starlette.requests import Request
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR.parent / "best_model.pth"

CLASS_NAMES: List[str] = ["cat", "dog", "wild"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PredictionResponse(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    device: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


def build_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_model(num_classes: int) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(2048, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )
    return model


class InferenceService:
    def __init__(
        self,
        model_path: Path,
        class_names: List[str],
        device: torch.device,
    ) -> None:
        self.model_path = model_path
        self.class_names = class_names
        self.device = device
        self.transform = build_transform()
        self.model = self._load_model()

    def _load_model(self) -> nn.Module:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at: {self.model_path}. "
                "Please place best_model.pth in the project root."
            )

        model = build_model(num_classes=len(self.class_names))
        state_dict = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid image file: {exc}"
            ) from exc

        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        return tensor

    @torch.inference_mode()
    def predict(self, tensor: torch.Tensor) -> PredictionResponse:
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())

        predicted_label = self.class_names[pred_idx]
        confidence = float(probs[pred_idx].item() * 100)
        probabilities = {
            self.class_names[i]: float(probs[i].item() * 100)
            for i in range(len(self.class_names))
        }

        return PredictionResponse(
            predicted_label=predicted_label,
            confidence=round(confidence, 4),
            probabilities={k: round(v, 4) for k, v in probabilities.items()},
            device=str(self.device),
        )


@lru_cache(maxsize=1)
def get_service() -> InferenceService:
    return InferenceService(
        model_path=MODEL_PATH,
        class_names=CLASS_NAMES,
        device=DEVICE,
    )


app = FastAPI(
    title="Animal Classifier Dashboard",
    description="Clean FastAPI backend for deep learning inference dashboard",
    version="1.0.0",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file.")

    service = get_service()
    tensor = service.preprocess(payload)
    return service.predict(tensor)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(
        status="ok",
        model_loaded=service.model is not None,
        device=str(service.device),
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() in {"1", "true", "yes"}
    uvicorn.run("app:app", host=host, port=port, reload=reload)
