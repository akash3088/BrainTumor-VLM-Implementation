"""
MedGemma Brain MRI Report Schema

Defines the structured output format expected from MedGemma.

This module does NOT:
- run MedGemma
- generate a report
- perform medical diagnosis

It only defines and validates the report structure.
"""

from __future__ import annotations

from typing import Any, Dict


class MedGemmaReportSchema:
    """
    Brain MRI AI-assisted report schema.
    """

    REPORT_TYPE = (
        "AI-Assisted Brain MRI Analysis Report"
    )

    REQUIRED_SECTIONS = [
        "findings",
        "ai_assisted_impression",
        "quantitative_analysis",
        "explainability",
        "limitations",
    ]

    @classmethod
    def create_empty_schema(cls) -> Dict[str, Any]:
        """
        Create an empty report structure.

        Values are intentionally empty because MedGemma
        will populate them later.
        """

        return {
            "report_type": cls.REPORT_TYPE,

            "findings": "",

            "ai_assisted_impression": "",

            "quantitative_analysis": {
                "predicted_tumor_type": None,
                "classification_confidence_percent": None,
                "tumor_area_mm2": None,
                "tumor_area_percent": None,
                "approximate_slice_volume_cm3": None,
                "approximate_location": None,
                "predicted_tumor_slices": None,
                "total_slices": None,
                "primary_slice_index": None,
            },

            "explainability": {
                "available": False,
                "target_class": None,
                "confidence_percent": None,
                "slice_number": None,
                "description": (
                    "Grad-CAM provides an AI "
                    "explainability visualization and "
                    "is not an independently verified "
                    "clinical finding."
                ),
            },

            "limitations": "",
        }

    @classmethod
    def validate(
        cls,
        report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate the structure of a generated report.
        """

        if not isinstance(
            report,
            dict,
        ):
            raise ValueError(
                "report must be a dictionary."
            )

        errors = []

        # ----------------------------------------------------------
        # Required top-level sections
        # ----------------------------------------------------------

        if report.get(
            "report_type"
        ) != cls.REPORT_TYPE:

            errors.append(
                "Invalid or missing report_type."
            )

        for section in cls.REQUIRED_SECTIONS:

            if section not in report:
                errors.append(
                    f"Missing required section: "
                    f"{section}"
                )

        # ----------------------------------------------------------
        # Text sections
        # ----------------------------------------------------------

        for section in (
            "findings",
            "ai_assisted_impression",
            "limitations",
        ):

            if section in report:

                if not isinstance(
                    report[section],
                    str,
                ):
                    errors.append(
                        f"{section} must be a string."
                    )

        # ----------------------------------------------------------
        # Quantitative analysis
        # ----------------------------------------------------------

        quantitative = report.get(
            "quantitative_analysis"
        )

        if not isinstance(
            quantitative,
            dict,
        ):

            errors.append(
                "quantitative_analysis must be a dictionary."
            )

        else:

            required_quantitative_fields = [
                "predicted_tumor_type",
                "classification_confidence_percent",
                "tumor_area_mm2",
                "tumor_area_percent",
                "approximate_slice_volume_cm3",
                "approximate_location",
                "predicted_tumor_slices",
                "total_slices",
                "primary_slice_index",
            ]

            for field in (
                required_quantitative_fields
            ):

                if field not in quantitative:

                    errors.append(
                        "Missing quantitative field: "
                        f"{field}"
                    )

        # ----------------------------------------------------------
        # Explainability
        # ----------------------------------------------------------

        explainability = report.get(
            "explainability"
        )

        if not isinstance(
            explainability,
            dict,
        ):

            errors.append(
                "explainability must be a dictionary."
            )

        else:

            if "available" not in explainability:
                errors.append(
                    "Explainability availability is missing."
                )

            if "description" not in explainability:
                errors.append(
                    "Explainability description is missing."
                )

        # ----------------------------------------------------------
        # Result
        # ----------------------------------------------------------

        return {
            "valid": len(errors) == 0,

            "errors": errors,

            "required_sections": (
                cls.REQUIRED_SECTIONS.copy()
            ),

            "schema_version": "1.0",
        }


def create_medgemma_report_schema() -> Dict[str, Any]:
    """
    Backward-compatible helper.
    """

    return (
        MedGemmaReportSchema.create_empty_schema()
    )