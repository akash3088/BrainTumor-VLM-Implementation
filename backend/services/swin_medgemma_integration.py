"""
Swin Transformer -> MedGemma Integration

Connects the existing Swin Transformer classification evidence
to the MedGemma analysis context.

This module does NOT:
- run Swin
- modify the Swin model
- retrain Swin
- run segmentation
- run Grad-CAM
- run MedGemma

It only extracts and validates classification evidence produced
by the existing Swin-based analysis pipeline.
"""

from __future__ import annotations

from typing import Any, Dict


class SwinMedGemmaIntegration:
    """
    Extracts Swin Transformer classification evidence for
    MedGemma.
    """

    SUPPORTED_CLASSES = {"GLI", "MEN", "PIT"}

    @classmethod
    def extract_classification(
        cls,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extract Swin classification evidence from the existing
        analysis result.
        """

        if not isinstance(analysis_result, dict):
            raise ValueError("analysis_result must be a dictionary.")

        classification = analysis_result.get("classification")

        if not isinstance(classification, dict):
            raise ValueError("Classification evidence is missing.")

        tumor_type = classification.get("tumor_type")

        if not isinstance(tumor_type, str):
            raise ValueError("Swin tumor type is missing.")

        tumor_type = tumor_type.strip().upper()

        if tumor_type not in cls.SUPPORTED_CLASSES:
            raise ValueError(
                f"Unsupported Swin tumor class: {tumor_type}. "
                f"Expected one of: "
                f"{sorted(cls.SUPPORTED_CLASSES)}"
            )

        confidence_percent = classification.get("confidence_percent")

        if confidence_percent is None:
            raise ValueError("Swin classification confidence is missing.")

        try:
            confidence_percent = float(confidence_percent)
        except (TypeError, ValueError) as exc:
            raise ValueError("Swin classification confidence must be numeric.") from exc

        if not 0.0 <= confidence_percent <= 100.0:
            raise ValueError(
                "Swin classification confidence must be " "between 0 and 100."
            )

        probabilities = classification.get(
            "probabilities",
            {},
        )

        if not isinstance(probabilities, dict):
            raise ValueError("Swin class probabilities must be a dictionary.")

        normalized_probabilities = {}

        for class_name, probability in probabilities.items():

            normalized_class = str(class_name).strip().upper()

            try:
                normalized_probability = float(probability)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid probability for class " f"{normalized_class}."
                ) from exc

            normalized_probabilities[normalized_class] = normalized_probability

        return {
            "source": "Swin Transformer",
            "model": classification.get(
                "model",
                "2D Swin Transformer",
            ),
            "predicted_tumor_type": tumor_type,
            "confidence_percent": confidence_percent,
            "probabilities": normalized_probabilities,
            "status": classification.get("status"),
            "classes": classification.get(
                "classes",
                [],
            ),
            "total_slices": classification.get("total_slices"),
            "slice_class_counts": classification.get(
                "slice_class_counts",
                {},
            ),
        }

    @classmethod
    def add_to_medgemma_context(
        cls,
        analysis_result: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Add validated Swin classification evidence to an
        existing MedGemma context.

        Returns a new context dictionary and does not mutate
        the original context.
        """

        if not isinstance(context, dict):
            raise ValueError("context must be a dictionary.")

        swin_evidence = cls.extract_classification(analysis_result)

        integrated_context = dict(context)

        existing_classification = integrated_context.get(
            "classification",
            {},
        )

        if not isinstance(existing_classification, dict):
            existing_classification = {}

        integrated_classification = dict(existing_classification)

        integrated_classification.update(
            {
                "source": swin_evidence["source"],
                "model": swin_evidence["model"],
                "predicted_tumor_type": (swin_evidence["predicted_tumor_type"]),
                "confidence_percent": (swin_evidence["confidence_percent"]),
                "probabilities": (swin_evidence["probabilities"]),
                "status": swin_evidence["status"],
                "classes": swin_evidence["classes"],
                "total_slices": (swin_evidence["total_slices"]),
                "slice_class_counts": (swin_evidence["slice_class_counts"]),
            }
        )

        integrated_context["classification"] = integrated_classification

        return integrated_context
