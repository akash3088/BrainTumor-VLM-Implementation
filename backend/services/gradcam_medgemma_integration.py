"""
Grad-CAM -> MedGemma Integration

Connects existing Swin Transformer Grad-CAM evidence to the
MedGemma analysis context.

This module does NOT:
- generate Grad-CAM
- modify the Swin model
- perform classification
- perform segmentation
- run MedGemma

It only extracts and validates existing explainability evidence.
"""

from __future__ import annotations

from typing import Any, Dict


class GradCAMMedGemmaIntegration:
    """
    Extracts existing Grad-CAM evidence for MedGemma.
    """

    @classmethod
    def extract_gradcam(
        cls,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, Any]:

        if not isinstance(analysis_result, dict):
            raise ValueError("analysis_result must be a dictionary.")

        gradcam = analysis_result.get("gradcam")

        if not isinstance(gradcam, dict):
            raise ValueError("Grad-CAM evidence is missing.")

        if gradcam.get("available") is not True:
            raise ValueError("Grad-CAM evidence is not available.")

        target_class = gradcam.get("target_class")

        predicted_class = gradcam.get("predicted_class")

        if not target_class:
            raise ValueError("Grad-CAM target class is missing.")

        if not predicted_class:
            raise ValueError("Grad-CAM predicted class is missing.")

        confidence_percent = gradcam.get("confidence_percent")

        if confidence_percent is None:
            raise ValueError("Grad-CAM confidence is missing.")

        try:
            confidence_percent = float(confidence_percent)
        except (TypeError, ValueError) as exc:
            raise ValueError("Grad-CAM confidence must be numeric.") from exc

        if not 0.0 <= confidence_percent <= 100.0:
            raise ValueError("Grad-CAM confidence must be between " "0 and 100.")

        slice_index = gradcam.get("slice_index")

        slice_number = gradcam.get("slice_number")

        if slice_index is None:
            raise ValueError("Grad-CAM slice index is missing.")

        return {
            "source": "Swin Transformer + Grad-CAM",
            "available": True,
            "model": gradcam.get("model"),
            "target_class": target_class,
            "target_class_index": gradcam.get("target_class_index"),
            "predicted_class": predicted_class,
            "confidence_percent": confidence_percent,
            "slice_index": slice_index,
            "slice_number": slice_number,
            "tumor_focused": gradcam.get(
                "tumor_focused",
                False,
            ),
            "visualizations": {
                "heatmap": gradcam.get("heatmap"),
                "overlay": gradcam.get("overlay"),
                "tumor_focused_heatmap": (gradcam.get("tumor_focused_heatmap")),
                "tumor_focused_overlay": (gradcam.get("tumor_focused_overlay")),
            },
            "interpretation": (
                "Grad-CAM is an explainability visualization "
                "showing image regions contributing to the "
                "model prediction. It must not be treated as "
                "independent clinical evidence."
            ),
        }

    @classmethod
    def add_to_medgemma_context(
        cls,
        analysis_result: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Add validated Grad-CAM evidence to an existing
        MedGemma context.

        The original context is not mutated.
        """

        if not isinstance(context, dict):
            raise ValueError("context must be a dictionary.")

        gradcam_evidence = cls.extract_gradcam(analysis_result)

        integrated_context = dict(context)

        existing_gradcam = integrated_context.get(
            "gradcam",
            {},
        )

        if not isinstance(
            existing_gradcam,
            dict,
        ):
            existing_gradcam = {}

        integrated_gradcam = dict(existing_gradcam)

        integrated_gradcam.update(
            {
                "source": gradcam_evidence["source"],
                "available": gradcam_evidence["available"],
                "model": gradcam_evidence["model"],
                "target_class": gradcam_evidence["target_class"],
                "target_class_index": (gradcam_evidence["target_class_index"]),
                "predicted_class": (gradcam_evidence["predicted_class"]),
                "confidence_percent": (gradcam_evidence["confidence_percent"]),
                "slice_index": (gradcam_evidence["slice_index"]),
                "slice_number": (gradcam_evidence["slice_number"]),
                "tumor_focused": (gradcam_evidence["tumor_focused"]),
                "visualizations": (gradcam_evidence["visualizations"]),
                "interpretation": (gradcam_evidence["interpretation"]),
            }
        )

        integrated_context["gradcam"] = integrated_gradcam

        return integrated_context
