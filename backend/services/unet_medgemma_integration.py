"""
Unified U-Net -> MedGemma Integration

Connects the existing Unified U-Net segmentation evidence
to the MedGemma analysis context.

This module does NOT:
- run U-Net
- modify U-Net
- retrain U-Net
- perform Swin classification
- generate Grad-CAM
- run MedGemma

It only extracts and validates segmentation evidence already
produced by the BrainTumor-VLM analysis pipeline.
"""

from __future__ import annotations

from typing import Any, Dict


class UNetMedGemmaIntegration:
    """
    Extracts Unified U-Net segmentation evidence for MedGemma.
    """

    @classmethod
    def extract_segmentation(
        cls,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extract segmentation and tumor measurement evidence
        from the existing analysis result.
        """

        if not isinstance(analysis_result, dict):
            raise ValueError("analysis_result must be a dictionary.")

        segmentation = analysis_result.get("segmentation")

        if not isinstance(segmentation, dict):
            raise ValueError("Segmentation evidence is missing.")

        available = segmentation.get("available")

        if available is not True:
            raise ValueError("Unified U-Net segmentation is not available.")

        model = segmentation.get("model")

        if not model:
            raise ValueError("Segmentation model information is missing.")

        tumor_analysis = segmentation.get("tumor_analysis")

        if not isinstance(tumor_analysis, dict):
            raise ValueError("Tumor analysis evidence is missing.")

        required_measurements = [
            "tumor_area_mm2",
            "tumor_area_percent",
            "approximate_slice_volume_cm3",
            "approximate_location",
            "tumor_area_pixels",
            "slice_thickness_mm",
            "pixel_area_mm2",
        ]

        for field in required_measurements:

            if tumor_analysis.get(field) is None:
                raise ValueError(f"Required tumor measurement is missing: " f"{field}")

        return {
            "source": "Unified U-Net",
            "available": available,
            "model": model,
            "checkpoint": segmentation.get("checkpoint"),
            "dataset": segmentation.get("dataset"),
            "input_modality_count": segmentation.get("input_modality_count"),
            "total_slices": segmentation.get("slice_count"),
            "predicted_tumor_slices": segmentation.get("predicted_tumor_slices"),
            "primary_slice_index": segmentation.get("primary_slice_index"),
            "tumor_measurements": {
                "tumor_area_mm2": tumor_analysis.get("tumor_area_mm2"),
                "tumor_area_percent": tumor_analysis.get("tumor_area_percent"),
                "approximate_slice_volume_cm3": (
                    tumor_analysis.get("approximate_slice_volume_cm3")
                ),
                "approximate_location": (tumor_analysis.get("approximate_location")),
                "tumor_area_pixels": (tumor_analysis.get("tumor_area_pixels")),
                "slice_thickness_mm": (tumor_analysis.get("slice_thickness_mm")),
                "pixel_area_mm2": (tumor_analysis.get("pixel_area_mm2")),
            },
        }

    @classmethod
    def add_to_medgemma_context(
        cls,
        analysis_result: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Add validated Unified U-Net evidence to an existing
        MedGemma context.

        Returns a new context dictionary and does not mutate
        the original context.
        """

        if not isinstance(context, dict):
            raise ValueError("context must be a dictionary.")

        unet_evidence = cls.extract_segmentation(analysis_result)

        integrated_context = dict(context)

        # ----------------------------------------------------------
        # Segmentation
        # ----------------------------------------------------------

        existing_segmentation = integrated_context.get(
            "segmentation",
            {},
        )

        if not isinstance(
            existing_segmentation,
            dict,
        ):
            existing_segmentation = {}

        integrated_segmentation = dict(existing_segmentation)

        integrated_segmentation.update(
            {
                "source": unet_evidence["source"],
                "available": unet_evidence["available"],
                "model": unet_evidence["model"],
                "checkpoint": unet_evidence["checkpoint"],
                "dataset": unet_evidence["dataset"],
                "input_modality_count": (unet_evidence["input_modality_count"]),
                "total_slices": (unet_evidence["total_slices"]),
                "predicted_tumor_slices": (unet_evidence["predicted_tumor_slices"]),
                "primary_slice_index": (unet_evidence["primary_slice_index"]),
            }
        )

        integrated_context["segmentation"] = integrated_segmentation

        # ----------------------------------------------------------
        # Tumor analysis
        # ----------------------------------------------------------

        existing_tumor_analysis = integrated_context.get(
            "tumor_analysis",
            {},
        )

        if not isinstance(
            existing_tumor_analysis,
            dict,
        ):
            existing_tumor_analysis = {}

        integrated_tumor_analysis = dict(existing_tumor_analysis)

        measurements = dict(
            integrated_tumor_analysis.get(
                "measurements",
                {},
            )
        )

        measurements.update(unet_evidence["tumor_measurements"])

        integrated_tumor_analysis["available"] = True

        integrated_tumor_analysis["source"] = unet_evidence["source"]

        integrated_tumor_analysis["measurements"] = measurements

        integrated_context["tumor_analysis"] = integrated_tumor_analysis

        return integrated_context
