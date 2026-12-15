"""Grad-CAM for the 1D CNN, and its agreement with the Morlet energy peak."""

from __future__ import annotations

import numpy as np
import torch


def grad_cam_1d(model, x, target_layer, target_class=None):
    """Grad-CAM heatmap of one window, interpolated to the window length and scaled to [0, 1].

    Fixed from the original code: it ran Grad-CAM on a freshly built, untrained
    model (no weights were loaded), used the deprecated
    ``register_backward_hook``, and never removed its hooks.
    """
    device = next(model.parameters()).device
    store = {}

    def forward_hook(_module, _inputs, output):
        store["activations"] = output

    def backward_hook(_module, _grad_in, grad_out):
        store["gradients"] = grad_out[0]

    handles = [
        target_layer.register_forward_hook(forward_hook),
        target_layer.register_full_backward_hook(backward_hook),
    ]
    try:
        model.eval()
        inp = torch.as_tensor(np.asarray(x), dtype=torch.float32).reshape(1, 1, -1).to(device)
        logits = model(inp)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        model.zero_grad()
        logits[0, target_class].backward()

        weights = store["gradients"].mean(dim=2, keepdim=True)
        cam = torch.relu((weights * store["activations"]).sum(dim=1)).squeeze(0).detach().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()

    cam = np.interp(np.arange(len(x)), np.linspace(0, len(x) - 1, len(cam)), cam)
    span = cam.max() - cam.min()
    return (cam - cam.min()) / span if span > 0 else np.zeros_like(cam)


def gradcam_near_peak(heatmap, peak, half_width=50, threshold=0.7):
    """True when the heatmap exceeds ``threshold`` within ``half_width`` samples of ``peak``.

    Fixed from the original code: a peak closer than ``half_width`` to the
    start gave a negative slice start, which silently returned an empty or
    wrong slice.
    """
    lo = max(0, peak - half_width)
    hi = min(len(heatmap), peak + half_width)
    return bool(np.any(heatmap[lo:hi] > threshold))
