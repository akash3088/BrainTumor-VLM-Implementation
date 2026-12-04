"""
Grad-CAM for the trained Swin Transformer classifier.

Supports:
    1. Raw Grad-CAM
    2. Style A - Tumor-focused Grad-CAM
    3. Style B - Whole-brain subtle Grad-CAM

The existing U-Net tumor mask can be supplied to constrain
the visualization without changing the Swin prediction.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.services.swin_inference_service import (
    SwinInferenceService,
    CLASS_NAMES,
)


class SwinGradCAM:
    """
    Grad-CAM engine for the trained Swin Transformer.

    Input:
        4-channel MRI slice
        [4, H, W]

    Optional:
        U-Net tumor mask
        [H, W]

    Output:
        Raw Grad-CAM
        Style A tumor-focused visualization
        Style B whole-brain subtle visualization
    """

    def __init__(self, swin_service=None):

        self.swin_service = (
            swin_service if swin_service is not None else SwinInferenceService()
        )

        self.model = self.swin_service.model
        self.device = self.swin_service.device

        self.activations = None
        self.gradients = None

        # ----------------------------------------------------
        # Final Swin feature block
        # ----------------------------------------------------

        self.target_layer = self.model.layers[-1].blocks[-1]

        self._register_hooks()

    # ========================================================
    # HOOKS
    # ========================================================

    def _register_hooks(self):

        def forward_hook(module, inputs, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)

        self.target_layer.register_full_backward_hook(backward_hook)

    # ========================================================
    # FEATURE MAP CONVERSION
    # ========================================================

    @staticmethod
    def _to_spatial_tensor(features):

        if features.ndim == 4:

            return features.permute(
                0,
                3,
                1,
                2,
            ).contiguous()

        if features.ndim == 3:

            batch, tokens, channels = features.shape

            spatial = int(tokens**0.5)

            if spatial * spatial != tokens:

                raise ValueError(
                    "Cannot convert Swin token representation "
                    f"{features.shape} into a square spatial map."
                )

            features = features.transpose(
                1,
                2,
            )

            return features.reshape(
                batch,
                channels,
                spatial,
                spatial,
            )

        raise ValueError("Unsupported Swin feature shape: " f"{features.shape}")

    # ========================================================
    # NORMALIZE MRI
    # ========================================================

    @staticmethod
    def _normalize_mri(image):

        base = np.asarray(
            image,
            dtype=np.float32,
        )

        base = np.nan_to_num(
            base,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        minimum = float(base.min())
        maximum = float(base.max())

        if maximum > minimum:

            base = (base - minimum) / (maximum - minimum)

        else:

            base = np.zeros_like(
                base,
                dtype=np.float32,
            )

        return np.clip(
            base,
            0.0,
            1.0,
        )

    # ========================================================
    # PREPARE TUMOR MASK
    # ========================================================

    @staticmethod
    def _prepare_tumor_mask(
        tumor_mask,
        height,
        width,
    ):
        """
        Prepare the U-Net tumor mask.

        Expected:
            [H, W]

        Returns:
            float32 mask in [0, 1]
        """

        if tumor_mask is None:

            return None

        mask = np.asarray(
            tumor_mask,
            dtype=np.float32,
        )

        mask = np.squeeze(mask)

        if mask.ndim != 2:

            raise ValueError("Tumor mask must be 2D. " f"Received shape: {mask.shape}")

        # ----------------------------------------------------
        # Resize mask if necessary.
        #
        # NEAREST preserves segmentation labels.
        # ----------------------------------------------------

        if mask.shape != (height, width):

            mask = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )

        # ----------------------------------------------------
        # Convert segmentation into binary mask.
        # ----------------------------------------------------

        mask = (mask > 0).astype(np.float32)

        return mask

    # ========================================================
    # GENERATE RAW HEATMAP
    # ========================================================

    def _generate_raw_cam(
        self,
        image,
        target_class=None,
    ):

        tensor = self.swin_service.prepare_image(image).to(self.device)

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        logits = self.model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predicted_index = int(
            torch.argmax(
                probabilities,
                dim=1,
            ).item()
        )

        if target_class is None:

            target_class = predicted_index

        target_class = int(target_class)

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        score = logits[
            0,
            target_class,
        ]

        score.backward()

        if self.activations is None:

            raise RuntimeError("Grad-CAM activations were not captured.")

        if self.gradients is None:

            raise RuntimeError("Grad-CAM gradients were not captured.")

        # ----------------------------------------------------
        # Convert feature representations
        # ----------------------------------------------------

        activations = self._to_spatial_tensor(self.activations)

        gradients = self._to_spatial_tensor(self.gradients)

        # ----------------------------------------------------
        # Gradient weights
        # ----------------------------------------------------

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        # ----------------------------------------------------
        # CAM
        # ----------------------------------------------------

        cam = (weights * activations).sum(
            dim=1,
            keepdim=True,
        )

        cam = torch.relu(cam)

        cam = cam.squeeze(0).squeeze(0).detach().cpu().numpy()

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        cam -= cam.min()

        maximum = cam.max()

        if maximum > 1e-8:

            cam /= maximum

        else:

            cam[:] = 0.0

        # ----------------------------------------------------
        # Resize to original MRI dimensions
        # ----------------------------------------------------

        original = np.asarray(
            image,
            dtype=np.float32,
        )

        height = original.shape[-2]
        width = original.shape[-1]

        cam = cv2.resize(
            cam,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        cam = np.clip(
            cam,
            0.0,
            1.0,
        )

        confidence = float(
            probabilities[
                0,
                target_class,
            ].item()
        )

        probability_dict = {
            CLASS_NAMES[index]: float(
                probabilities[
                    0,
                    index,
                ].item()
            )
            for index in range(len(CLASS_NAMES))
        }

        return (
            cam,
            predicted_index,
            target_class,
            confidence,
            probability_dict,
        )

    # ========================================================
    # STYLE A
    # ========================================================

    @staticmethod
    def _style_a(
        base,
        cam,
        tumor_mask,
    ):
        """
        STYLE A:

        Normal brain remains grayscale.

        Grad-CAM colors appear ONLY inside
        the U-Net tumor region.

        This is the preferred tumor-focused style.
        """

        if tumor_mask is None:

            raise ValueError("Style A requires a tumor mask.")

        # ----------------------------------------------------
        # Create color heatmap
        # ----------------------------------------------------

        heatmap_uint8 = (cam * 255.0).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        # ----------------------------------------------------
        # Convert grayscale MRI to BGR
        # ----------------------------------------------------

        base_uint8 = (base * 255.0).astype(np.uint8)

        base_bgr = cv2.cvtColor(
            base_uint8,
            cv2.COLOR_GRAY2BGR,
        )

        # ----------------------------------------------------
        # Slightly soften tumor mask boundary
        # ----------------------------------------------------

        soft_mask = cv2.GaussianBlur(
            tumor_mask,
            (7, 7),
            0,
        )

        soft_mask = np.clip(
            soft_mask,
            0.0,
            1.0,
        )

        # ----------------------------------------------------
        # Heatmap strength
        # ----------------------------------------------------

        # Keep the heatmap visible inside tumor
        # without making it opaque.
        alpha = soft_mask[..., None] * 0.80

        result = (
            base_bgr.astype(np.float32) * (1.0 - alpha)
            + heatmap.astype(np.float32) * alpha
        )

        result = np.clip(
            result,
            0,
            255,
        ).astype(np.uint8)

        return result

    # ========================================================
    # STYLE B
    # ========================================================

    @staticmethod
    def _style_b(
        base,
        cam,
        tumor_mask,
    ):
        """
        STYLE B:

        The entire brain receives a subtle Grad-CAM
        coloration.

        The tumor region receives a much stronger
        Grad-CAM visualization.

        Outside tumor:
            subtle

        Inside tumor:
            strong
        """

        # ----------------------------------------------------
        # Heatmap
        # ----------------------------------------------------

        heatmap_uint8 = (cam * 255.0).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        base_uint8 = (base * 255.0).astype(np.uint8)

        base_bgr = cv2.cvtColor(
            base_uint8,
            cv2.COLOR_GRAY2BGR,
        )

        # ----------------------------------------------------
        # Whole-brain subtle heatmap
        # ----------------------------------------------------

        subtle_alpha = 0.16

        result = (
            base_bgr.astype(np.float32) * (1.0 - subtle_alpha)
            + heatmap.astype(np.float32) * subtle_alpha
        )

        # ----------------------------------------------------
        # Strong tumor heatmap
        # ----------------------------------------------------

        if tumor_mask is not None:

            soft_mask = cv2.GaussianBlur(
                tumor_mask,
                (7, 7),
                0,
            )

            soft_mask = np.clip(
                soft_mask,
                0.0,
                1.0,
            )

            strong_alpha = soft_mask[..., None] * 0.78

            result = (
                result * (1.0 - strong_alpha)
                + heatmap.astype(np.float32) * strong_alpha
            )

        result = np.clip(
            result,
            0,
            255,
        ).astype(np.uint8)

        return result

    # ========================================================
    # PUBLIC GENERATE
    # ========================================================

    def generate(
        self,
        image,
        target_class=None,
        tumor_mask=None,
    ):
        """
        Generate all Grad-CAM visualizations.

        Parameters
        ----------
        image:
            4-channel MRI slice [4,H,W]

        target_class:
            Optional Swin class index.

        tumor_mask:
            Optional U-Net segmentation mask [H,W].

        Returns
        -------
        dict
        """

        # ----------------------------------------------------
        # Raw Grad-CAM
        # ----------------------------------------------------

        (
            cam,
            predicted_index,
            target_class,
            confidence,
            probability_dict,
        ) = self._generate_raw_cam(
            image,
            target_class,
        )

        original_image = np.asarray(
            image,
            dtype=np.float32,
        )

        base = self._normalize_mri(original_image[0])

        height = base.shape[0]
        width = base.shape[1]

        prepared_mask = self._prepare_tumor_mask(
            tumor_mask,
            height,
            width,
        )

        # ----------------------------------------------------
        # Raw heatmap
        # ----------------------------------------------------

        heatmap_uint8 = (cam * 255.0).astype(np.uint8)

        raw_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        # ----------------------------------------------------
        # Existing raw overlay
        # ----------------------------------------------------

        base_uint8 = (base * 255.0).astype(np.uint8)

        base_bgr = cv2.cvtColor(
            base_uint8,
            cv2.COLOR_GRAY2BGR,
        )

        raw_overlay = cv2.addWeighted(
            base_bgr,
            0.55,
            raw_heatmap,
            0.45,
            0,
        )

        # ----------------------------------------------------
        # New Style A
        # ----------------------------------------------------

        style_a = None
        style_a_overlay = None

        if prepared_mask is not None:

            style_a = self._style_a(
                base,
                cam,
                prepared_mask,
            )

            style_a_overlay = style_a.copy()

        # ----------------------------------------------------
        # New Style B
        # ----------------------------------------------------

        style_b = self._style_b(
            base,
            cam,
            prepared_mask,
        )

        style_b_overlay = style_b.copy()

        return {
            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------
            "target_class": target_class,
            "target_class_name": CLASS_NAMES[target_class],
            "predicted_class": CLASS_NAMES[predicted_index],
            "predicted_index": predicted_index,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": probability_dict,
            # ------------------------------------------------
            # Raw Grad-CAM
            # ------------------------------------------------
            "heatmap": cam,
            "raw_heatmap": raw_heatmap,
            "overlay": raw_overlay,
            # ------------------------------------------------
            # Style A
            # ------------------------------------------------
            "style_a": style_a,
            "style_a_overlay": style_a_overlay,
            # ------------------------------------------------
            # Style B
            # ------------------------------------------------
            "style_b": style_b,
            "style_b_overlay": style_b_overlay,
            # ------------------------------------------------
            # Mask information
            # ------------------------------------------------
            "tumor_mask_used": prepared_mask is not None,
        }


# ============================================================
# QUICK MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SWIN GRAD-CAM VISUALIZATION TEST")
    print("=" * 70)

    service = SwinInferenceService()

    gradcam = SwinGradCAM(swin_service=service)

    print()
    print("Grad-CAM target layer:")
    print(gradcam.target_layer)

    # --------------------------------------------------------
    # Connectivity test
    # --------------------------------------------------------

    test_image = np.random.randn(
        4,
        256,
        256,
    ).astype(np.float32)

    print()
    print("Test input shape:")
    print(test_image.shape)

    try:

        result = gradcam.generate(test_image)

        print()
        print("-" * 70)
        print("GRAD-CAM TEST RESULT")
        print("-" * 70)

        print(
            "Predicted class :",
            result["predicted_class"],
        )

        print(
            "Confidence      :",
            f"{result['confidence_percent']:.2f}%",
        )

        print()
        print(
            "Raw heatmap     :",
            result["heatmap"].shape,
        )

        print(
            "Style A         :",
            "Requires U-Net mask",
        )

        print(
            "Style B         :",
            result["style_b"].shape,
        )

        print()
        print("=" * 70)
        print("GRAD-CAM VISUALIZATION MODULE PASSED")
        print("=" * 70)

    except Exception as exc:

        print()
        print("=" * 70)
        print("GRAD-CAM VISUALIZATION MODULE FAILED")
        print("=" * 70)

        print(
            type(exc).__name__,
            ":",
            str(exc),
        )

        raise
