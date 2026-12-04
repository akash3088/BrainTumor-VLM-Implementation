"""
MedGemma Report Output Parser

Converts the raw MedGemma Brain MRI report into the
structured report schema defined in 6.14.

This module does NOT:
- generate text
- run MedGemma
- perform medical diagnosis
- invent missing information

It only structures the generated output.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from backend.services.medgemma_report_schema import (
    MedGemmaReportSchema,
)


class MedGemmaReportOutputParser:

    SECTION_HEADERS = {
        "findings": "FINDINGS",
        "ai_assisted_impression": ("AI-ASSISTED IMPRESSION"),
        "quantitative_analysis": ("QUANTITATIVE ANALYSIS"),
        "explainability": "EXPLAINABILITY",
        "limitations": "LIMITATIONS",
    }

    @classmethod
    def _extract_sections(
        cls,
        report_text: str,
    ) -> Dict[str, str]:

        if not isinstance(
            report_text,
            str,
        ):
            raise ValueError("report_text must be a string.")

        text = report_text.strip()

        if not text:
            raise ValueError("report_text cannot be empty.")

        positions = []

        for key, header in cls.SECTION_HEADERS.items():

            pattern = re.compile(rf"(?im)^\s*{re.escape(header)}\s*:?\s*$")

            match = pattern.search(text)

            if match:
                positions.append(
                    (
                        match.start(),
                        match.end(),
                        key,
                    )
                )

        positions.sort(key=lambda item: item[0])

        sections = {}

        for index, (
            start,
            end,
            key,
        ) in enumerate(positions):

            next_start = (
                positions[index + 1][0] if index + 1 < len(positions) else len(text)
            )

            content = text[end:next_start].strip()

            sections[key] = content

        return sections

    @staticmethod
    def _extract_value(
        text: str,
        label: str,
    ) -> Any:

        if not isinstance(
            text,
            str,
        ):
            return None

        pattern = re.compile(rf"(?im)^\s*{re.escape(label)}\s*:\s*(.+?)\s*$")

        match = pattern.search(text)

        if not match:
            return None

        return match.group(1).strip()

    @staticmethod
    def _to_float(
        value: Any,
    ) -> Any:
        """
        Convert a value such as:

            3508.0
            3508.0 mm2
            5.35%
            3.508 cm3

        into a numeric value.
        """

        if value is None:
            return None

        if isinstance(
            value,
            (int, float),
        ):
            return float(value)

        text = str(value).strip()

        # Extract the first numeric value, including
        # decimals and optional scientific notation.
        match = re.search(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)" r"(?:[eE][-+]?\d+)?",
            text,
        )

        if not match:
            return value

        try:
            return float(match.group(0))

        except (
            TypeError,
            ValueError,
        ):
            return value

    @classmethod
    def parse_quantitative_analysis(
        cls,
        text: str,
    ) -> Dict[str, Any]:

        return {
            "predicted_tumor_type": (
                cls._extract_value(
                    text,
                    "Predicted tumor category",
                )
            ),
            "classification_confidence_percent": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Classification confidence",
                    )
                )
            ),
            "tumor_area_mm2": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Tumor area",
                    )
                )
            ),
            "tumor_area_percent": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Tumor area percentage",
                    )
                )
            ),
            "approximate_slice_volume_cm3": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Approximate slice volume",
                    )
                )
            ),
            "approximate_location": (
                cls._extract_value(
                    text,
                    "Approximate location",
                )
            ),
            "predicted_tumor_slices": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Predicted tumor-containing slices",
                    )
                )
            ),
            "total_slices": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Total slices",
                    )
                )
            ),
            "primary_slice_index": (
                cls._to_float(
                    cls._extract_value(
                        text,
                        "Primary slice index",
                    )
                )
            ),
        }

    @classmethod
    def parse(
        cls,
        report_text: str,
        source_context: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:

        sections = cls._extract_sections(report_text)

        if not sections:
            raise ValueError("No recognized report sections found.")

        quantitative = cls.parse_quantitative_analysis(
            sections.get(
                "quantitative_analysis",
                "",
            )
        )

        # ----------------------------------------------------------
        # Use validated source evidence as fallback for fields
        # omitted by MedGemma.
        # ----------------------------------------------------------

        if source_context:

            source_quantitative = source_context.get(
                "tumor_analysis",
                {},
            ).get(
                "measurements",
                {},
            )

            source_classification = source_context.get(
                "classification",
                {},
            )

            source_segmentation = source_context.get(
                "segmentation",
                {},
            )

            quantitative["predicted_tumor_type"] = quantitative[
                "predicted_tumor_type"
            ] or source_classification.get("predicted_tumor_type")

            quantitative["classification_confidence_percent"] = (
                quantitative["classification_confidence_percent"]
                if quantitative["classification_confidence_percent"] is not None
                else source_classification.get("confidence_percent")
            )

            quantitative["tumor_area_mm2"] = (
                quantitative["tumor_area_mm2"]
                if quantitative["tumor_area_mm2"] is not None
                else source_quantitative.get("tumor_area_mm2")
            )

            quantitative["tumor_area_percent"] = (
                quantitative["tumor_area_percent"]
                if quantitative["tumor_area_percent"] is not None
                else source_quantitative.get("tumor_area_percent")
            )

            quantitative["approximate_slice_volume_cm3"] = (
                quantitative["approximate_slice_volume_cm3"]
                if quantitative["approximate_slice_volume_cm3"] is not None
                else source_quantitative.get("approximate_slice_volume_cm3")
            )

            quantitative["approximate_location"] = quantitative[
                "approximate_location"
            ] or source_quantitative.get("approximate_location")

            quantitative["predicted_tumor_slices"] = (
                quantitative["predicted_tumor_slices"]
                if quantitative["predicted_tumor_slices"] is not None
                else source_segmentation.get("predicted_tumor_slices")
            )

            quantitative["total_slices"] = (
                quantitative["total_slices"]
                if quantitative["total_slices"] is not None
                else source_segmentation.get("total_slices")
            )

            quantitative["primary_slice_index"] = (
                quantitative["primary_slice_index"]
                if quantitative["primary_slice_index"] is not None
                else source_segmentation.get("primary_slice_index")
            )

        gradcam = (
            source_context.get(
                "gradcam",
                {},
            )
            if source_context
            else {}
        )

        structured_report = {
            "report_type": (MedGemmaReportSchema.REPORT_TYPE),
            "findings": sections.get(
                "findings",
                "",
            ),
            "ai_assisted_impression": (
                sections.get(
                    "ai_assisted_impression",
                    "",
                )
            ),
            "quantitative_analysis": (quantitative),
            "explainability": {
                "available": gradcam.get(
                    "available",
                    False,
                ),
                "target_class": gradcam.get("target_class"),
                "confidence_percent": (gradcam.get("confidence_percent")),
                "slice_number": gradcam.get("slice_number"),
                "description": sections.get(
                    "explainability",
                    (
                        "Grad-CAM provides an AI "
                        "explainability visualization "
                        "and is not an independently "
                        "verified clinical finding."
                    ),
                ),
            },
            "limitations": sections.get(
                "limitations",
                "",
            ),
        }

        return structured_report


def parse_medgemma_report(
    report_text: str,
    source_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:

    return MedGemmaReportOutputParser.parse(
        report_text,
        source_context,
    )
