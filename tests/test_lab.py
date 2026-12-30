from io import BytesIO

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app
from src.data import digits, split, tensor
from src.explain import grad_cam
from src.models import build

client = TestClient(app)


def test_data_transform_and_group_separation():
    images, labels, groups, _ = digits()
    assert tensor(images[0]).shape == (3, 64, 64)
    partitions = split(labels, groups, 42)
    groups = [set(np.asarray(groups)[partition]) for partition in partitions]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_grad_cam():
    model, layer = build("cnn", 10)
    logits, heat = grad_cam(model.eval(), layer, torch.ones(1, 3, 64, 64))
    assert logits.shape == (10,)
    assert heat.shape == (64, 64)
    assert 0 <= heat.min() <= heat.max() <= 1


def test_api_rejects_invalid_images():
    assert client.post("/api/analyze", content=b"text").status_code == 415
    assert client.post("/api/analyze", headers={"content-type": "image/png"}, content=b"invalid").status_code == 422
    assert client.get("/api/sample/2000").status_code == 404


def test_blank_and_oversized_images():
    data = BytesIO()
    Image.new("L", (64, 64), 128).save(data, format="PNG")
    headers = {"content-type": "image/png"}
    assert client.post("/api/analyze", headers=headers, content=data.getvalue()).json()["status"] == "rejected"
    assert client.post("/api/analyze", headers=headers, content=b"0" * (2_097_153)).status_code == 413


def test_checkpoint_and_api_workflow():
    import base64
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["checkpoint_exists"]
    encoded = client.get("/api/sample/100").json()["image"].split(",")[1]
    response = client.post("/api/analyze", headers={"content-type": "image/png"}, content=base64.b64decode(encoded))
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"classified", "uncertain"}
    assert len(body["alternatives"]) == 3
    assert body["overlay"].startswith("data:image/png;base64,")

