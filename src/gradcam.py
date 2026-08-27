"""
gradcam.py – Grad-CAM Visualisation for VisionServe (Day 4)
============================================================

Implements Gradient-weighted Class Activation Mapping (Grad-CAM) for
explaining which spatial regions of an input image the model focused on
when making a prediction.

Grad-CAM mechanism (Selvaraju et al., 2017):
---------------------------------------------
1. Pick a target convolutional layer (typically the last one, which has
   the most semantic spatial information).
2. Forward pass: register a hook to capture the layer's activation maps
   A ∈ R^(C × H × W) (C channels, H×W spatial grid).
3. Backward pass: register a hook to capture the gradient of the target
   class score with respect to those activations, ∂y^c / ∂A_k.
4. Global average-pool the gradients over the spatial axes to get
   per-channel weights α_k = (1/HW) Σ_{i,j} (∂y^c / ∂A_k_{ij}).
5. Weighted combination: L^c = ReLU( Σ_k α_k · A_k ).
   ReLU discards channels that negatively influence the class score —
   we only want to highlight *supporting* evidence.
6. Upsample L^c to the original input resolution for overlay.

Architecture-specific target layers:
- ResNet-18:       ``model.layer4``    — final residual block (7×7 feature map at 224px input)
- EfficientNet-B0: ``model.features[-1]`` — final MBConv block

Usage:
    from src.gradcam import GradCAM, overlay_heatmap_on_image

    cam = GradCAM(model, target_layer=model.layer4)   # ResNet-18
    heatmap = cam.generate_heatmap(input_tensor, target_class=5)
    blended = overlay_heatmap_on_image(original_rgb, heatmap)
    plt.imshow(blended); plt.savefig("gradcam.png")
    cam.remove_hooks()
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── GradCAM class ────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN-based classifiers.

    Supports any model where a target convolutional ``nn.Module`` can be
    identified.  Tested with ResNet-18 (``model.layer4``) and
    EfficientNet-B0 (``model.features[-1]``).

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.  Should be on the target device.
    target_layer : nn.Module
        The convolutional layer to extract activations from.  Choose the
        last conv block before the global average pool for best results.

    Examples
    --------
    ResNet-18::

        cam = GradCAM(resnet18_model, target_layer=resnet18_model.layer4)

    EfficientNet-B0::

        cam = GradCAM(effnet_model, target_layer=effnet_model.features[-1])
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model        = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        # Register hooks — must call remove_hooks() when done to avoid leaks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    # ── Hook callbacks ────────────────────────────────────────────────────────

    def _save_activations(
        self,
        module: nn.Module,
        input: Tuple,
        output: torch.Tensor,
    ) -> None:
        """Forward hook: captures the layer's output activations."""
        self._activations = output.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_input: Tuple,
        grad_output: Tuple,
    ) -> None:
        """Backward hook: captures the gradient flowing into this layer."""
        self._gradients = grad_output[0].detach()

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Run a forward+backward pass and generate a Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor : torch.Tensor
            Pre-processed image tensor of shape (1, C, H, W), on the same
            device as the model.  Apply the same normalisation used during
            training (``get_eval_transforms()``).
        target_class : int, optional
            Class index to explain.  If None, uses ``argmax`` of the model's
            output (i.e. explains the predicted class).

        Returns
        -------
        heatmap : np.ndarray
            Float32 array of shape (H, W), values in [0, 1], upsampled to
            the spatial size of ``input_tensor``.  Higher values = regions
            the model weighted most heavily for the target class.
        """
        self.model.eval()

        # ── Forward pass ─────────────────────────────────────────────────────
        output = self.model(input_tensor)  # (1, num_classes)

        if target_class is None:
            target_class = int(output.argmax(dim=1).item())

        # ── Backward pass for the target class ───────────────────────────────
        self.model.zero_grad()
        # Score for the target class (scalar); retain_graph=False is fine
        # because we don't need the computation graph after this call.
        score = output[0, target_class]
        score.backward()

        # ── Compute Grad-CAM weights ──────────────────────────────────────────
        # gradients : (1, C, H', W')
        # activations: (1, C, H', W')
        gradients   = self._gradients    # type: ignore[assignment]
        activations = self._activations  # type: ignore[assignment]

        if gradients is None or activations is None:
            raise RuntimeError(
                "Hooks did not fire.  Ensure the target_layer is actually "
                "part of the forward pass for this input."
            )

        # Global average pool over H'×W' → (1, C, 1, 1)
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum: (1, C, H', W') → (1, 1, H', W')
        cam = (weights * activations).sum(dim=1, keepdim=True)

        # ReLU: only positive contributions matter for the target class
        cam = F.relu(cam)

        # ── Upsample to input resolution ─────────────────────────────────────
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cam   = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam   = cam.squeeze().cpu().numpy()   # (H, W)

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        """
        Detach the forward and backward hooks from the target layer.

        Call this when you are done generating heatmaps to avoid memory
        leaks — hooks hold references to the captured tensors and prevent
        garbage collection of the model's intermediate outputs.
        """
        self._fwd_hook.remove()
        self._bwd_hook.remove()
        self._activations = None
        self._gradients   = None


# ─── Overlay helper ───────────────────────────────────────────────────────────

def overlay_heatmap_on_image(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap onto the original RGB image.

    Converts the heatmap to a 'jet' colourmap overlay and alpha-blends
    it with the original image.  The output is suitable for saving with
    ``plt.imshow()`` or ``PIL.Image.fromarray()``.

    Parameters
    ----------
    original_image : np.ndarray
        RGB image array of shape (H, W, 3).  Values should be in [0, 255]
        (uint8) or [0.0, 1.0] (float).  If float, it is scaled to uint8
        internally.
    heatmap : np.ndarray
        Float32 array of shape (H, W) with values in [0, 1], as returned
        by ``GradCAM.generate_heatmap()``.
    alpha : float
        Blend weight for the heatmap overlay (default 0.4).
        0.0 = original image only; 1.0 = heatmap only.

    Returns
    -------
    blended : np.ndarray
        uint8 RGB array of shape (H, W, 3) suitable for display or saving.
    """
    import matplotlib.cm as _cm

    # Normalise original image to [0, 255] uint8
    img = original_image.copy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    # Apply 'jet' colourmap to heatmap → RGBA float in [0, 1]
    jet_colormap = _cm.get_cmap("jet")
    heatmap_rgba = jet_colormap(heatmap)            # (H, W, 4) float
    heatmap_rgb  = (heatmap_rgba[..., :3] * 255).astype(np.uint8)   # (H, W, 3)

    # Alpha blend: blended = (1 - alpha) * img + alpha * heatmap_rgb
    blended = (
        (1.0 - alpha) * img.astype(np.float32)
        + alpha * heatmap_rgb.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return blended


# ─── Convenience: get default target layer by model type ─────────────────────

def get_default_target_layer(model: nn.Module) -> nn.Module:
    """
    Return the recommended Grad-CAM target layer for supported architectures.

    - ResNet-18/34/50/…  → ``model.layer4``
    - EfficientNet-B0/…  → ``model.features[-1]``

    Parameters
    ----------
    model : nn.Module
        A model built by ``build_resnet18()`` or ``build_efficientnet_b0()``.

    Returns
    -------
    layer : nn.Module
        The target convolutional block to hook.

    Raises
    ------
    AttributeError
        If the model has neither ``layer4`` nor ``features`` attributes
        (i.e. an unsupported architecture).
    """
    if hasattr(model, "layer4"):
        # ResNet family: layer4 is the final residual block
        return model.layer4                    # type: ignore[return-value]
    elif hasattr(model, "features"):
        # EfficientNet family: features[-1] is the last MBConv block
        return model.features[-1]              # type: ignore[return-value]
    else:
        raise AttributeError(
            "Cannot determine Grad-CAM target layer: model has neither "
            "'layer4' (ResNet) nor 'features' (EfficientNet) attributes. "
            "Pass the target layer explicitly to GradCAM(model, target_layer=...)."
        )
