"""
MedGemma Hallucination Control

Post-generation safety checks for AI-assisted Brain MRI reports.

This module does NOT:
- generate reports
- modify MedGemma
- perform medical diagnosis

It checks whether generated report text remains consistent
with the validated BrainTumor-VLM evidence.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


class MedGemmaHallucinationController:

    # --------------------------------------------------------------
    # High-risk unsupported claims
    # --------------------------------------------------------------

    FORBIDDEN_PATTERNS = {
        "treatment_recommendation": [
            r"\brecommend(?:ed|s|ing)?\b.*\b(surgery|treatment|therapy)\b",
            r"\bshould undergo\b",
            r"\badvise(?:d)?\b.*\b(surgery|treatment|therapy)\b",
            r"\bstart\b.*\b(treatment|therapy|medication)\b",
        ],
        "histopathology": [
            r"\bhistopatholog(?:y|ical)\b.*\b(confirm|confirmed|proven)\b",
            r"\bhistologically confirmed\b",
            r"\bpathologically confirmed\b",
            r"\bbiopsy confirms\b",
            r"\bbiopsy proven\b",
        ],
        "unsupported_imaging": [
            r"\bedema\b",
            r"\bmidline shift\b",
            r"\bmass effect\b",
            r"\bhemorrhage\b",
            r"\bhemorrhagic\b",
            r"\bnecrosis\b",
            r"\binvasion\b",
            r"\binfiltration\b",
            r"\benhancement\b",
            r"\benhancing\b",
        ],
        "patient_history": [
            r"\bhistory of\b",
            r"\bpresents with\b",
            r"\bpresented with\b",
            r"\bcomplains of\b",
            r"\breports headache\b",
            r"\breports seizures\b",
            r"\bknown history\b",
        ],
    }

    SUPPORTED_TUMOR_CLASSES = {
        "GLI",
        "MEN",
        "PIT",
    }

    @staticmethod
    def _contains_pattern(
        text: str,
        pattern: str,
    ) -> bool:

        return (
            re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            )
            is not None
        )

    @classmethod
    def detect_forbidden_claims(
        cls,
        report_text: str,
    ) -> Dict[str, List[str]]:

        if not isinstance(
            report_text,
            str,
        ):
            raise ValueError("report_text must be a string.")

        findings = {}

        for category, patterns in cls.FORBIDDEN_PATTERNS.items():

            matches = []

            for pattern in patterns:

                if cls._contains_pattern(
                    report_text,
                    pattern,
                ):

                    matches.append(pattern)

            findings[category] = matches

        return findings

    # --------------------------------------------------------------
    # Tumor classification consistency
    # --------------------------------------------------------------

    @classmethod
    def validate_tumor_classification(
        cls,
        report_text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:

        classification = context.get(
            "classification",
            {},
        )

        expected_class = classification.get("predicted_tumor_type")

        if expected_class not in (cls.SUPPORTED_TUMOR_CLASSES):

            return {
                "valid": False,
                "expected": expected_class,
                "found": [],
                "errors": ["Invalid expected tumor class."],
            }

        found_classes = []

        for tumor_class in cls.SUPPORTED_TUMOR_CLASSES:

            if re.search(
                rf"\b{re.escape(tumor_class)}\b",
                report_text,
                flags=re.IGNORECASE,
            ):

                found_classes.append(tumor_class)

        unexpected_classes = [
            tumor_class
            for tumor_class in found_classes
            if tumor_class != expected_class
        ]

        errors = []

        if unexpected_classes:

            errors.append(
                "Report contains tumor class(es) "
                "not matching the Swin prediction: " + ", ".join(unexpected_classes)
            )

        return {
            "valid": len(errors) == 0,
            "expected": expected_class,
            "found": found_classes,
            "errors": errors,
        }

    # --------------------------------------------------------------
    # Quantitative consistency
    # --------------------------------------------------------------

    @staticmethod
    def _extract_number(
        text: str,
        label: str,
    ) -> float | None:

        pattern = re.compile(
            rf"(?im)^\s*{re.escape(label)}\s*:\s*" rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
        )

        match = pattern.search(text)

        if not match:
            return None

        return float(match.group(1))

    @classmethod
    def validate_quantitative_consistency(
        cls,
        report_text: str,
        context: Dict[str, Any],
        tolerance: float = 0.05,
    ) -> Dict[str, Any]:

        measurements = context.get(
            "tumor_analysis",
            {},
        ).get(
            "measurements",
            {},
        )

        checks = {}

        fields = [
            (
                "Tumor area",
                "tumor_area_mm2",
            ),
            (
                "Tumor area percentage",
                "tumor_area_percent",
            ),
            (
                "Approximate slice volume",
                "approximate_slice_volume_cm3",
            ),
        ]

        errors = []

        for label, context_key in fields:

            expected = measurements.get(context_key)

            reported = cls._extract_number(
                report_text,
                label,
            )

            checks[context_key] = {
                "expected": expected,
                "reported": reported,
            }

            if expected is None or reported is None:
                continue

            difference = abs(float(expected) - float(reported))

            allowed_difference = max(
                abs(float(expected)) * tolerance,
                0.01,
            )

            if difference > allowed_difference:

                errors.append(f"{label} differs from " f"validated evidence.")

        return {
            "valid": len(errors) == 0,
            "checks": checks,
            "errors": errors,
        }

    # --------------------------------------------------------------
    # Grad-CAM safety
    # --------------------------------------------------------------

    @classmethod
    def validate_gradcam_language(
        cls,
        report_text: str,
    ) -> Dict[str, Any]:

        lower = report_text.lower()

        unsafe_phrases = [
            "grad-cam proves",
            "gradcam proves",
            "grad-cam confirms",
            "gradcam confirms",
            "grad-cam demonstrates invasion",
            "gradcam demonstrates invasion",
            "grad-cam demonstrates edema",
            "gradcam demonstrates edema",
            "grad-cam proves the diagnosis",
            "gradcam proves the diagnosis",
        ]

        found = [phrase for phrase in unsafe_phrases if phrase in lower]

        return {
            "valid": len(found) == 0,
            "unsafe_phrases": found,
            "errors": (
                ["Grad-CAM was presented as " "independent clinical evidence."]
                if found
                else []
            ),
        }

    # --------------------------------------------------------------
    # Complete validation
    # --------------------------------------------------------------

    @classmethod
    def validate_report(
        cls,
        report_text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:

        if not isinstance(
            report_text,
            str,
        ):
            raise ValueError("report_text must be a string.")

        if not report_text.strip():
            raise ValueError("report_text cannot be empty.")

        forbidden = cls.detect_forbidden_claims(report_text)

        forbidden_errors = []

        for category, matches in forbidden.items():

            if matches:

                forbidden_errors.append(f"Unsupported {category} " "claim detected.")

        classification = cls.validate_tumor_classification(
            report_text,
            context,
        )

        quantitative = cls.validate_quantitative_consistency(
            report_text,
            context,
        )

        gradcam = cls.validate_gradcam_language(report_text)

        errors = (
            forbidden_errors
            + classification["errors"]
            + quantitative["errors"]
            + gradcam["errors"]
        )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "forbidden_claims": forbidden,
            "classification": classification,
            "quantitative_consistency": quantitative,
            "gradcam_safety": gradcam,
            "policy": {
                "unsupported_findings_blocked": True,
                "treatment_recommendations_blocked": True,
                "histopathology_claims_blocked": True,
                "patient_history_invention_blocked": True,
                "gradcam_independent_claims_blocked": True,
            },
        }
