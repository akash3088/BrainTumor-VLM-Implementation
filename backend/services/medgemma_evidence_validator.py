"""
MedGemma Evidence Validation

Validates that the structured evidence supplied to MedGemma
comes only from the existing BrainTumor-VLM analysis pipeline.

This module does NOT:
- run MedGemma
- perform classification
- perform segmentation
- generate Grad-CAM
- generate clinical reports

It acts as a safety gate before report generation.
"""

from __future__ import annotations

from typing import Any, Dict


class MedGemmaEvidenceValidator:
    """
    Validates structured evidence before it is supplied
    to MedGemma for report generation.
    """

    SUPPORTED_TUMOR_CLASSES = {
        "GLI",
        "MEN",
        "PIT",
    }

    REQUIRED_CONTEXT_SECTIONS = {
        "classification",
        "segmentation",
        "tumor_analysis",
        "gradcam",
        "visualizations",
        "evidence_policy",
    }

    FORBIDDEN_UNSUPPORTED_FINDINGS = {
        "patient_history",
        "symptoms",
        "clinical_history",
        "treatment",
        "treatment_recommendation",
        "medication",
        "pathology",
        "histopathology",
        "histological_confirmation",
        "edema",
        "enhancement",
        "mass_effect",
        "midline_shift",
        "necrosis",
        "hemorrhage",
        "invasion",
    }

    @classmethod
    def validate_context(
        cls,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate the complete MedGemma evidence context.

        Returns a validation result containing:
        - valid
        - validated_sections
        - warnings
        - errors
        - policy
        """

        if not isinstance(context, dict):
            raise ValueError("context must be a dictionary.")

        errors = []
        warnings = []

        # ----------------------------------------------------------
        # 1. Required sections
        # ----------------------------------------------------------

        missing_sections = cls.REQUIRED_CONTEXT_SECTIONS - set(context.keys())

        if missing_sections:
            errors.append(
                "Missing required context sections: "
                + ", ".join(sorted(missing_sections))
            )

        # ----------------------------------------------------------
        # 2. Classification validation
        # ----------------------------------------------------------

        classification = context.get("classification")

        if not isinstance(
            classification,
            dict,
        ):
            errors.append("Classification evidence is missing.")
        else:
            tumor_type = classification.get("predicted_tumor_type")

            if tumor_type not in (cls.SUPPORTED_TUMOR_CLASSES):
                errors.append("Unsupported or missing predicted " "tumor type.")

            confidence = classification.get("confidence_percent")

            if confidence is None:
                errors.append("Classification confidence is missing.")
            else:
                try:
                    confidence = float(confidence)

                    if not 0.0 <= confidence <= 100.0:
                        errors.append(
                            "Classification confidence " "must be between 0 and 100."
                        )

                except (
                    TypeError,
                    ValueError,
                ):
                    errors.append("Classification confidence " "must be numeric.")

            if not classification.get("model"):
                errors.append("Classification model source " "is missing.")

        # ----------------------------------------------------------
        # 3. Segmentation validation
        # ----------------------------------------------------------

        segmentation = context.get("segmentation")

        if not isinstance(
            segmentation,
            dict,
        ):
            errors.append("Segmentation evidence is missing.")
        else:
            if segmentation.get("available") is not True:

                errors.append("Segmentation evidence is not available.")

            if not segmentation.get("model"):
                errors.append("Segmentation model source " "is missing.")

        # ----------------------------------------------------------
        # 4. Tumor measurement validation
        # ----------------------------------------------------------

        tumor_analysis = context.get("tumor_analysis")

        if not isinstance(
            tumor_analysis,
            dict,
        ):
            errors.append("Tumor analysis evidence is missing.")
        else:
            measurements = tumor_analysis.get(
                "measurements",
                {},
            )

            if not isinstance(
                measurements,
                dict,
            ):
                errors.append("Tumor measurements must be " "a dictionary.")

        # ----------------------------------------------------------
        # 5. Grad-CAM validation
        # ----------------------------------------------------------

        gradcam = context.get("gradcam")

        if not isinstance(
            gradcam,
            dict,
        ):
            errors.append("Grad-CAM evidence is missing.")
        else:
            if gradcam.get("available") is not True:

                errors.append("Grad-CAM evidence is not available.")

            if not gradcam.get("interpretation"):
                errors.append("Grad-CAM interpretation policy " "is missing.")

            else:
                interpretation = str(gradcam.get("interpretation")).lower()

                if (
                    "not be treated as" not in interpretation
                    and "not" not in interpretation
                ):
                    warnings.append(
                        "Grad-CAM interpretation policy "
                        "should explicitly restrict "
                        "clinical interpretation."
                    )

        # ----------------------------------------------------------
        # 6. Evidence policy validation
        # ----------------------------------------------------------

        evidence_policy = context.get("evidence_policy")

        if not isinstance(
            evidence_policy,
            dict,
        ):
            errors.append("Evidence policy is missing.")
        else:
            expected_policy = {
                "allow_patient_demographics": False,
                "allow_symptoms": False,
                "allow_treatment_recommendations": False,
                "allow_unobserved_imaging_findings": False,
                "allow_histopathology_claims": False,
            }

            for key, expected_value in expected_policy.items():

                actual_value = evidence_policy.get(key)

                if actual_value != expected_value:
                    errors.append(
                        f"Evidence policy violation: "
                        f"{key} must be "
                        f"{expected_value}."
                    )

        # ----------------------------------------------------------
        # 7. Detect forbidden unsupported evidence
        # ----------------------------------------------------------

        forbidden_present = []

        for key in context.keys():

            normalized_key = str(key).strip().lower()

            if normalized_key in (cls.FORBIDDEN_UNSUPPORTED_FINDINGS):
                forbidden_present.append(key)

        if forbidden_present:
            errors.append(
                "Unsupported clinical evidence fields "
                "present in context: "
                + ", ".join(
                    map(
                        str,
                        forbidden_present,
                    )
                )
            )

        # ----------------------------------------------------------
        # 8. Build validation result
        # ----------------------------------------------------------

        validated_sections = []

        for section in (
            "classification",
            "segmentation",
            "tumor_analysis",
            "gradcam",
            "visualizations",
            "evidence_policy",
        ):

            if section in context and section not in missing_sections:
                validated_sections.append(section)

        valid = len(errors) == 0

        return {
            "valid": valid,
            "validated_sections": (validated_sections),
            "warnings": warnings,
            "errors": errors,
            "policy": {
                "system_generated_evidence_only": True,
                "unsupported_clinical_findings_allowed": False,
                "histopathology_claims_allowed": False,
                "treatment_recommendations_allowed": False,
                "patient_history_invention_allowed": False,
                "gradcam_as_independent_clinical_finding": False,
            },
        }

    @classmethod
    def validate_analysis_result(
        cls,
        analysis_result: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate both the original analysis result and the
        constructed MedGemma context.

        This verifies that the major evidence sources actually
        exist in the original system output.
        """

        if not isinstance(
            analysis_result,
            dict,
        ):
            raise ValueError("analysis_result must be a dictionary.")

        source_checks = {
            "classification": isinstance(
                analysis_result.get("classification"),
                dict,
            ),
            "segmentation": isinstance(
                analysis_result.get("segmentation"),
                dict,
            ),
            "gradcam": isinstance(
                analysis_result.get("gradcam"),
                dict,
            ),
        }

        result = cls.validate_context(context)

        result["source_validation"] = source_checks

        if not all(source_checks.values()):
            result["valid"] = False

            missing_sources = [
                name for name, available in source_checks.items() if not available
            ]

            result["errors"].append(
                "Missing source analysis sections: " + ", ".join(missing_sources)
            )

        return result
