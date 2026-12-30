import torch
from torch.nn.functional import interpolate


def grad_cam(model, layer, image):
    activations = []

    def capture(_, inputs, output):
        activations.append(output)

    with torch.enable_grad():
        handle = layer.register_forward_hook(capture)
        try:
            logits = model(image)
            category = logits.argmax(dim=1).item()
            feature_map = activations[0]
            gradient, = torch.autograd.grad(logits[0, category], feature_map)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heat = (weights * feature_map).sum(dim=1, keepdim=True).relu()
            heat = interpolate(heat, image.shape[-2:], mode="bilinear", align_corners=False)
            heat = heat / heat.max().clamp_min(1e-8)
            return logits.detach()[0], heat.detach()[0, 0]
        finally:
            handle.remove()

