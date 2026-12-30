from base64 import b64encode
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .data import digits, tensor
from .explain import grad_cam
from .models import build

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "results/digits/model.pth"
LIMIT = 2 * 1024 * 1024
app = FastAPI(title="DermaFungi AI Learning Lab", version="1.0")
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
lock = Lock()
loaded = None


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + b64encode(stream.getvalue()).decode("ascii")


def get_model():
    global loaded
    if loaded is None:
        if not CHECKPOINT.exists():
            raise HTTPException(503, "Run the digit training command to create a checkpoint.")
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        if state["domain"] != "handwritten-digits":
            raise HTTPException(503, "This learning interface requires a digit checkpoint.")
        torch.set_num_threads(2)
        model, layer = build(state["model"], len(state["classes"]))
        model.load_state_dict(state["weights"])
        loaded = state, model.eval(), layer
    return loaded


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "domain": "handwritten-digits", "checkpoint_exists": CHECKPOINT.is_file()}


@app.get("/api/sample/{index}")
def sample(index: int):
    images, labels, _, _ = digits()
    if not 0 <= index < len(images):
        raise HTTPException(404, "Sample index must be between 0 and 1796.")
    return {"image": png(images[index].resize((192, 192), Image.Resampling.NEAREST)), "label": str(labels[index])}


@app.post("/api/analyze")
async def analyze(request: Request):
    if request.headers.get("content-type") not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Use a PNG or JPEG image of a handwritten digit.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > LIMIT:
            raise HTTPException(413, "The image must be 2 MB or smaller.")
        payload.extend(chunk)
    try:
        with Image.open(BytesIO(payload), formats=["JPEG", "PNG"]) as original:
            if original.width * original.height > 4_000_000:
                raise HTTPException(413, "The image must be at most four megapixels.")
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "The file could not be decoded as a supported image.") from error
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if min(image.size) < 8 or gray.std() < 8:
        return {"status": "rejected", "message": "The image is too small or has too little contrast."}
    if np.mean(np.ptp(np.asarray(image, dtype=np.int16), axis=2)) > 8:
        return {"status": "rejected", "message": "Use a grayscale digit, such as the sample provided."}

    # A hook changes model-local state during a forward pass, so serialize inference.
    with lock:
        state, model, layer = get_model()
        logits, heat = grad_cam(model, layer, tensor(image, state["size"]).unsqueeze(0))
    scores = (logits / state["temperature"]).softmax(0)
    top = scores.topk(min(3, len(scores)))
    size = state["size"]
    original = ImageOps.pad(image, (size, size))
    heat_pixels = np.uint8(heat.numpy() * 255)
    heat_image = Image.fromarray(np.stack((heat_pixels, heat_pixels // 4, 255 - heat_pixels), axis=2))
    confidence = float(top.values[0])
    return {
        "status": "classified" if confidence >= state["threshold"] else "uncertain",
        "domain": state["domain"], "model": state["model"], "confidence_threshold": state["threshold"],
        "alternatives": [{"label": state["classes"][index], "score": float(score)}
                         for score, index in zip(top.values, top.indices.tolist())],
        "heatmap": png(heat_image), "overlay": png(Image.blend(original, heat_image, 0.42)),
    }

