"""
MedGemma Analysis Context Builder

Builds a structured, evidence-only context from the existing
BrainTumor-VLM analysis pipeline.

Sources:
- Swin Transformer -> classification
- Unified U-Net -> segmentation and measurements
- Grad-CAM -> explainability
- Existing visualization outputs -> visualization references

This module does NOT:
- run MedGemma
- generate reports
- create new medical findings
- invent patient information
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict


class MedGemmaContextBuilder:
    """
    Builds the structured evidence context supplied to MedGemma.
    """

    @staticmethod
    def _safe_dict(value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return value
        return {}

    @classmethod
    def build(
        cls,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, Any]:

        if not isinstance(
            analysis_result,
            dict,
        ):
            raise ValueError(
                "analysis_result must be a dictionary."
            )

        classification = cls._safe_dict(
            analysis_result.get(
                "classification"
            )
        )

        segmentation = cls._safe_dict(
            analysis_result.get(
                "segmentation"
            )
        )

        tumor_analysis = cls._safe_dict(
            segmentation.get(
                "tumor_analysis"
            )
        )

        gradcam = cls._safe_dict(
            analysis_result.get(
                "gradcam"
            )
        )

        visualization = cls._safe_dict(
            segmentation.get(
                "visualization"
            )
        )

        # ----------------------------------------------------------
        # Classification
        # ----------------------------------------------------------

        predicted_tumor_type = (
            classification.get(
                "tumor_type"
            )
            or classification.get(
                "predicted_tumor_type"
            )
            or classification.get(
                "predicted_class"
            )
        )

        classification_context = {
            "source": "Swin Transformer",

            "model": classification.get(
                "model"
            ),

            "predicted_tumor_type": (
                predicted_tumor_type
            ),

            "predicted_index": classification.get(
                "predicted_index"
            ),

            "confidence_percent": classification.get(
                "confidence_percent"
            ),

            "status": classification.get(
                "status"
            ),

            "classes": classification.get(
                "classes",
                ["GLI", "MEN", "PIT"],
            ),

            "probabilities": classification.get(
                "probabilities",
                {},
            ),

            "total_slices": classification.get(
                "total_slices"
            ),

            "slice_class_counts": classification.get(
                "slice_class_counts",
                {},
            ),
        }

        # ----------------------------------------------------------
        # Segmentation
        # ----------------------------------------------------------

        total_slices = (
            segmentation.get(
                "slice_count"
            )
            if segmentation.get(
                "slice_count"
            ) is not None
            else segmentation.get(
                "total_slices"
            )
        )

        segmentation_context = {
            "available": segmentation.get(
                "available",
                False,
            ),

            "source": "Unified U-Net",

            "model": segmentation.get(
                "model"
            ),

            "checkpoint": segmentation.get(
                "checkpoint"
            ),

            "dataset": segmentation.get(
                "dataset"
            ),

            "input_modality_count": (
                segmentation.get(
                    "input_modality_count"
                )
            ),

            "total_slices": total_slices,

            "predicted_tumor_slices": (
                segmentation.get(
                    "predicted_tumor_slices"
                )
            ),

            "primary_slice_index": (
                segmentation.get(
                    "primary_slice_index"
                )
            ),
        }

        # ----------------------------------------------------------
        # Tumor measurements
        # ----------------------------------------------------------

        tumor_measurements = {
            "tumor_area_mm2": tumor_analysis.get(
                "tumor_area_mm2"
            ),

            "tumor_area_percent": tumor_analysis.get(
                "tumor_area_percent"
            ),

            "approximate_slice_volume_cm3": (
                tumor_analysis.get(
                    "approximate_slice_volume_cm3"
                )
            ),

            "approximate_location": (
                tumor_analysis.get(
                    "approximate_location"
                )
            ),

            "tumor_area_pixels": (
                tumor_analysis.get(
                    "tumor_area_pixels"
                )
            ),

            "slice_thickness_mm": (
                tumor_analysis.get(
                    "slice_thickness_mm"
                )
            ),

            "pixel_area_mm2": (
                tumor_analysis.get(
                    "pixel_area_mm2"
                )
            ),
        }

        tumor_analysis_context = {
            "available": True,

            "source": "Unified U-Net",

            "measurements": tumor_measurements,

            # Keep flattened values for compatibility.
            **tumor_measurements,
        }

        # ----------------------------------------------------------
        # Grad-CAM
        # ----------------------------------------------------------

        gradcam_interpretation = (
            "Grad-CAM is an AI explainability "
            "visualization showing image regions "
            "contributing to the model prediction. "
            "It is not an independently verified "
            "clinical finding and must not be used "
            "as independent clinical evidence."
        )

        gradcam_context = {
            "available": gradcam.get(
                "available",
                False,
            ),

            "source": gradcam.get(
                "model",
                "Swin Transformer + Grad-CAM",
            ),

            "model": gradcam.get(
                "model"
            ),

            "target_class": gradcam.get(
                "target_class"
            ),

            "target_class_index": (
                gradcam.get(
                    "target_class_index"
                )
            ),

            "predicted_class": gradcam.get(
                "predicted_class"
            ),

            "confidence_percent": (
                gradcam.get(
                    "confidence_percent"
                )
            ),

            "slice_index": gradcam.get(
                "slice_index"
            ),

            "slice_number": gradcam.get(
                "slice_number"
            ),

            "tumor_focused": gradcam.get(
                "tumor_focused",
                False,
            ),

            "visualizations": {
                "heatmap": gradcam.get(
                    "heatmap"
                ),

                "overlay": gradcam.get(
                    "overlay"
                ),

                "tumor_focused_heatmap": (
                    gradcam.get(
                        "tumor_focused_heatmap"
                    )
                ),

                "tumor_focused_overlay": (
                    gradcam.get(
                        "tumor_focused_overlay"
                    )
                ),
            },

            "interpretation": (
                gradcam_interpretation
            ),
        }

        # ----------------------------------------------------------
        # Visualization references
        # ----------------------------------------------------------

        visualizations_context = {
            "mri_image": visualization.get(
                "mri_image"
            ),

            "tumor_mask": visualization.get(
                "tumor_mask"
            ),

            "segmentation_overlay": (
                visualization.get(
                    "segmentation_overlay"
                )
            ),

            "gradcam_heatmap": (
                visualization.get(
                    "gradcam_heatmap"
                )
                or gradcam.get(
                    "heatmap"
                )
            ),

            "gradcam_overlay": (
                visualization.get(
                    "gradcam_overlay"
                )
                or gradcam.get(
                    "overlay"
                )
            ),

            "gradcam_tumor_focused_heatmap": (
                visualization.get(
                    "gradcam_tumor_focused_heatmap"
                )
                or gradcam.get(
                    "tumor_focused_heatmap"
                )
            ),

            "gradcam_tumor_focused_overlay": (
                visualization.get(
                    "gradcam_tumor_focused_overlay"
                )
                or gradcam.get(
                    "tumor_focused_overlay"
                )
            ),
        }

        # ----------------------------------------------------------
        # Evidence safety policy
        # ----------------------------------------------------------

        evidence_policy = {
            "system_generated_evidence_only": True,

            "allow_patient_demographics": False,

            "allow_symptoms": False,

            "allow_treatment_recommendations": False,

            "allow_unobserved_imaging_findings": False,

            "allow_histopathology_claims": False,

            "allow_patient_history_invention": False,

            "allow_unsupported_clinical_findings": False,

            "allow_gradcam_as_independent_clinical_finding": False,

            "description": (
                "MedGemma may use only evidence produced "
                "by the existing BrainTumor-VLM pipeline. "
                "Unsupported clinical findings, invented "
                "patient information, treatment recommendations, "
                "and histopathology claims are prohibited."
            ),
        }

        # ----------------------------------------------------------
        # Final context
        # ----------------------------------------------------------

        context = {
            "task": {
                "type": (
                    "AI-assisted Brain MRI analysis"
                ),

                "purpose": (
                    "Generate a clinical-style narrative "
                    "from validated AI-generated evidence."
                ),
            },

            "study": {
                "study_type": segmentation.get(
                    "dataset"
                ),

                "input_modality_count": (
                    segmentation.get(
                        "input_modality_count"
                    )
                ),

                "total_slices": total_slices,
            },

            "classification": (
                classification_context
            ),

            "segmentation": (
                segmentation_context
            ),

            "tumor_analysis": (
                tumor_analysis_context
            ),

            "gradcam": (
                gradcam_context
            ),

            "visualizations": (
                visualizations_context
            ),

            "evidence_policy": (
                evidence_policy
            ),
        }

        return context


def build_medgemma_context(
    analysis_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Backward-compatible helper.
    """

    return MedGemmaContextBuilder.build(
        analysis_result
    )