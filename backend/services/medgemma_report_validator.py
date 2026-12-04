"""
MedGemma Report Validation

Phase 6.19

Final validation layer for the structured Brain MRI report.

Validates:
- Report structure
- Required sections
- Required quantitative fields
- Quantitative value ranges
- Tumor classification
- Grad-CAM consistency
- Hallucination-control policy
"""

from __future__ import annotations

from typing import Any, Dict

from backend.services.medgemma_hallucination_control import (
    MedGemmaHallucinationController,
)


class MedGemmaReportValidator:

    # --------------------------------------------------------------
    # Required report structure
    # --------------------------------------------------------------

    REQUIRED_SECTIONS = (
        "findings",
        "ai_assisted_impression",
        "quantitative_analysis",
        "explainability",
        "limitations",
    )

    REQUIRED_QUANTITATIVE_FIELDS = (
        "predicted_tumor_type",
        "classification_confidence_percent",
        "tumor_area_mm2",
        "tumor_area_percent",
        "approximate_slice_volume_cm3",
        "approximate_location",
        "predicted_tumor_slices",
        "total_slices",
        "primary_slice_index",
    )

    REQUIRED_EXPLAINABILITY_FIELDS = (
        "available",
        "target_class",
        "confidence_percent",
        "slice_number",
        "description",
    )

    SUPPORTED_TUMOR_CLASSES = {
        "GLI",
        "MEN",
        "PIT",
    }

    # --------------------------------------------------------------
    # Basic validation helpers
    # --------------------------------------------------------------

    @staticmethod
    def _require_dict(
        value: Any,
        name: str,
    ) -> None:

        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a dictionary.")

    @staticmethod
    def _require_non_empty_text(
        value: Any,
        name: str,
    ) -> None:

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty text.")

    @staticmethod
    def _require_number(
        value: Any,
        name: str,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> float:

        if isinstance(value, bool) or not isinstance(
            value,
            (int, float),
        ):
            raise ValueError(f"{name} must be numeric.")

        numeric_value = float(value)

        if minimum is not None and numeric_value < minimum:
            raise ValueError(f"{name} must be >= {minimum}, " f"got {numeric_value}.")

        if maximum is not None and numeric_value > maximum:
            raise ValueError(f"{name} must be <= {maximum}, " f"got {numeric_value}.")

        return numeric_value

    # --------------------------------------------------------------
    # Report structure validation
    # --------------------------------------------------------------

    @classmethod
    def validate_schema(
        cls,
        report: Dict[str, Any],
    ) -> bool:

        cls._require_dict(
            report,
            "report",
        )

        for section in cls.REQUIRED_SECTIONS:

            if section not in report:
                raise ValueError(f"Missing required report section: " f"{section}")

        cls._require_non_empty_text(
            report["findings"],
            "report.findings",
        )

        cls._require_non_empty_text(
            report["ai_assisted_impression"],
            "report.ai_assisted_impression",
        )

        cls._require_non_empty_text(
            report["limitations"],
            "report.limitations",
        )

        quantitative = report["quantitative_analysis"]

        cls._require_dict(
            quantitative,
            "report.quantitative_analysis",
        )

        for field in cls.REQUIRED_QUANTITATIVE_FIELDS:

            if field not in quantitative:
                raise ValueError(f"Missing quantitative field: " f"{field}")

        explainability = report["explainability"]

        cls._require_dict(
            explainability,
            "report.explainability",
        )

        for field in cls.REQUIRED_EXPLAINABILITY_FIELDS:

            if field not in explainability:
                raise ValueError(f"Missing explainability field: " f"{field}")

        return True

    # --------------------------------------------------------------
    # Quantitative validation
    # --------------------------------------------------------------

    @classmethod
    def validate_quantitative_fields(
        cls,
        report: Dict[str, Any],
    ) -> bool:

        quantitative = report["quantitative_analysis"]

        tumor_type = str(quantitative["predicted_tumor_type"]).strip().upper()

        if tumor_type not in cls.SUPPORTED_TUMOR_CLASSES:

            raise ValueError("Unsupported predicted tumor type: " f"{tumor_type}")

        cls._require_number(
            quantitative["classification_confidence_percent"],
            "classification_confidence_percent",
            0.0,
            100.0,
        )

        cls._require_number(
            quantitative["tumor_area_mm2"],
            "tumor_area_mm2",
            0.0,
        )

        cls._require_number(
            quantitative["tumor_area_percent"],
            "tumor_area_percent",
            0.0,
            100.0,
        )

        cls._require_number(
            quantitative["approximate_slice_volume_cm3"],
            "approximate_slice_volume_cm3",
            0.0,
        )

        cls._require_non_empty_text(
            quantitative["approximate_location"],
            "approximate_location",
        )

        predicted_tumor_slices = cls._require_number(
            quantitative["predicted_tumor_slices"],
            "predicted_tumor_slices",
            0.0,
        )

        total_slices = cls._require_number(
            quantitative["total_slices"],
            "total_slices",
            1.0,
        )

        primary_slice_index = cls._require_number(
            quantitative["primary_slice_index"],
            "primary_slice_index",
            0.0,
        )

        if predicted_tumor_slices > total_slices:

            raise ValueError("predicted_tumor_slices cannot " "exceed total_slices.")

        if primary_slice_index >= total_slices:

            raise ValueError("primary_slice_index must be " "within total_slices.")

        return True

    # --------------------------------------------------------------
    # Grad-CAM validation
    # --------------------------------------------------------------

    @classmethod
    def validate_explainability(
        cls,
        report: Dict[str, Any],
        context: Dict[str, Any],
    ) -> bool:

        explainability = report["explainability"]

        gradcam_context = context.get(
            "gradcam",
            {},
        )

        cls._require_dict(
            gradcam_context,
            "context.gradcam",
        )

        report_target = str(explainability["target_class"]).strip().upper()

        context_target = (
            str(
                gradcam_context.get(
                    "target_class",
                    "",
                )
            )
            .strip()
            .upper()
        )

        if context_target and report_target != context_target:

            raise ValueError(
                "Report Grad-CAM target class " "does not match validated context."
            )

        report_confidence = cls._require_number(
            explainability["confidence_percent"],
            "explainability.confidence_percent",
            0.0,
            100.0,
        )

        context_confidence = gradcam_context.get("confidence_percent")

        if context_confidence is not None:

            context_confidence = float(context_confidence)

            if abs(report_confidence - context_confidence) > 0.05:

                raise ValueError(
                    "Report Grad-CAM confidence " "does not match validated context."
                )

        report_slice_number = cls._require_number(
            explainability["slice_number"],
            "explainability.slice_number",
            1.0,
        )

        context_slice_number = gradcam_context.get("slice_number")

        if context_slice_number is not None:

            if int(report_slice_number) != int(context_slice_number):

                raise ValueError(
                    "Report Grad-CAM slice number " "does not match validated context."
                )

        cls._require_non_empty_text(
            explainability["description"],
            "explainability.description",
        )

        return True

    # --------------------------------------------------------------
    # Hallucination control
    # --------------------------------------------------------------

    @classmethod
    def validate_hallucination_policy(
        cls,
        report: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:

        quantitative = report["quantitative_analysis"]

        explainability = report["explainability"]

        report_text = f"""
FINDINGS

{report["findings"]}

AI-ASSISTED IMPRESSION

{report["ai_assisted_impression"]}

QUANTITATIVE ANALYSIS

Predicted tumor category:
{quantitative["predicted_tumor_type"]}

Classification confidence:
{quantitative["classification_confidence_percent"]}

Tumor area:
{quantitative["tumor_area_mm2"]}

Tumor area percentage:
{quantitative["tumor_area_percent"]}

Approximate slice volume:
{quantitative["approximate_slice_volume_cm3"]}

Approximate location:
{quantitative["approximate_location"]}

Predicted tumor slices:
{quantitative["predicted_tumor_slices"]}

Total slices:
{quantitative["total_slices"]}

Primary slice index:
{quantitative["primary_slice_index"]}

EXPLAINABILITY

Target class:
{explainability["target_class"]}

Confidence:
{explainability["confidence_percent"]}

Slice number:
{explainability["slice_number"]}

{explainability["description"]}

LIMITATIONS

{report["limitations"]}
"""

        result = MedGemmaHallucinationController.validate_report(
            report_text,
            context,
        )

        if not isinstance(result, dict):

            raise ValueError(
                "Hallucination-control validator " "returned an invalid result."
            )

        if result.get("valid") is not True:

            errors = result.get(
                "errors",
                ["Unknown hallucination-control error."],
            )

            raise ValueError(
                "Hallucination-control validation failed: " + "; ".join(errors)
            )

        return result

    # --------------------------------------------------------------
    # Complete Phase 6.19 validation
    # --------------------------------------------------------------

    @classmethod
    def validate_report(
        cls,
        report: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:

        cls._require_dict(
            report,
            "report",
        )

        cls._require_dict(
            context,
            "context",
        )

        # 1. Report structure
        cls.validate_schema(
            report,
        )

        # 2. Quantitative fields
        cls.validate_quantitative_fields(
            report,
        )

        # 3. Grad-CAM consistency
        cls.validate_explainability(
            report,
            context,
        )

        # 4. Hallucination control
        hallucination_result = cls.validate_hallucination_policy(
            report,
            context,
        )

        return {
            "valid": True,
            "schema_valid": True,
            "quantitative_fields_valid": True,
            "explainability_valid": True,
            "hallucination_control_valid": True,
            "hallucination_details": hallucination_result,
            "message": ("MedGemma report validation passed."),
        }


# --------------------------------------------------------------
# Backward-compatible helper
# --------------------------------------------------------------


def validate_medgemma_report(
    report: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, Any]:

    return MedGemmaReportValidator.validate_report(
        report,
        context,
    )
