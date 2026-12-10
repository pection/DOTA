"""Grad-CAM heatmaps (Fig. 4): which image regions drive the prediction.

The target is the sum of the scores of the predicted characters (up to and
including [EOS]). Gradients are taken at the output of the last ResNet stage.
"""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def grad_cam(model, image):
    """image: (1, C, H, W) tensor. Returns (predicted text, heatmap (H, W) in [0, 1])."""
    store = {}

    def hook(_module, _inputs, output):
        output.retain_grad()
        store["feats"] = output

    handle = model.backbone.layer4.register_forward_hook(hook)
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            emissions = model(image)
            ids = model.decode_ids(emissions.detach())[0]
            eos = (ids == model.tokenizer.EOS).nonzero()
            end = int(eos[0]) + 1 if len(eos) else ids.numel()
            target = emissions[0, torch.arange(end), ids[:end]].sum()
            target.backward()
        feats, grads = store["feats"], store["feats"].grad
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return model.tokenizer.decode(ids), cam.detach().cpu().numpy()


def _jet(x):
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], -1)


def overlay(image, heatmap, alpha=0.5):
    """Blend a heatmap (h, w in [0, 1]) over a PIL image; returns a PIL image."""
    image = image.convert("RGB")
    heat = Image.fromarray(np.uint8(_jet(heatmap) * 255)).resize(image.size, Image.BILINEAR)
    return Image.blend(image, heat, alpha)
