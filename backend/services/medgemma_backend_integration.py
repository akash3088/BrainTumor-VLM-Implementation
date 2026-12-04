"""
MedGemma Backend Integration

Phase 6.21 - Backend Integration

Connects the existing BrainTumor-VLM analysis pipeline with
the MedGemma reporting pipeline.

Existing AI pipeline:

    ZIP
      ↓
    Swin Classification
      ↓
    Unified U-Net Segmentation
      ↓
    Grad-CAM
      ↓
    result.json

MedGemma pipeline:

    result.json
      ↓
    Context Builder
      ↓
    Swin Integration
      ↓
    U-Net Integration
      ↓
    Grad-CAM Integration
      ↓
    Evidence Validation
      ↓
    MRI Input Preparation
      ↓
    Clinical Prompt Builder
      ↓
    MedGemma
      ↓
    Report Output Parser
      ↓
    Report Validator
      ↓
    Report Persistence

This module does NOT:
- run Swin classification directly
- run U-Net segmentation directly
- generate Grad-CAM directly
- replace the existing frontend
- expose the Report API
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.swin_medgemma_integration import (
    SwinMedGemmaIntegration,
)

from backend.services.unet_medgemma_integration import (
    UNetMedGemmaIntegration,
)

from backend.services.gradcam_medgemma_integration import (
    GradCAMMedGemmaIntegration,
)

from backend.services.medgemma_evidence_validator import (
    MedGemmaEvidenceValidator,
)

from backend.services.mri_vlm_input import (
    MRIVLMInputService,
)

from backend.services.medgemma_prompt import (
    MedGemmaClinicalPromptBuilder,
)

from backend.services.medgemma_service import (
    MedGemmaService,
)

from backend.services.medgemma_report_output import (
    MedGemmaReportOutputParser,
)

from backend.services.medgemma_report_validator import (
    MedGemmaReportValidator,
)

from backend.services.medgemma_report_persistence import (
    MedGemmaReportPersistence,
)


class MedGemmaBackendIntegration:
    """
    Orchestrates the complete MedGemma backend workflow.
    """

    SUPPORTED_TUMOR_CLASSES = {
        "GLI",
        "MEN",
        "PIT",
    }

    # Exact headings expected by the existing report parser.
    REPORT_HEADINGS = (
        "FINDINGS",
        "AI-ASSISTED IMPRESSION",
        "QUANTITATIVE ANALYSIS",
        "EXPLAINABILITY",
        "LIMITATIONS",
    )

    # ==============================================================
    # HEADING ALIASES
    # ==============================================================

    # MedGemma sometimes produces small spelling errors in section
    # headings. These are formatting errors, not report content.
    #
    # IMPORTANT:
    # We only normalize these when they appear as a heading line.
    # We do NOT globally replace words inside report content.
    #
    # This preserves the working MEN/PIT behavior while fixing the
    # GLI generation seen in testing.
    REPORT_HEADING_ALIASES = {
        # Correct heading
        "FINDINGS": "FINDINGS",
        # Common MedGemma variations observed in GLI generation
        "AI-ASSISSTED IMPRESSON": "AI-ASSISTED IMPRESSION",
        "AI-ASSISTED IMPRESSON": "AI-ASSISTED IMPRESSION",
        "AI-ASSISTED IMPRESSION": "AI-ASSISTED IMPRESSION",
        "QUANTITATVE ANALYSIS": "QUANTITATIVE ANALYSIS",
        "QUANTITATIVE ANALYSIS": "QUANTITATIVE ANALYSIS",
        "EXPLAINABILITY": "EXPLAINABILITY",
        "LIMITATIONS": "LIMITATIONS",
    }

    # ==============================================================
    # MRI IMAGE
    # ==============================================================

    @staticmethod
    def _load_mri_image(
        analysis_result: Dict[str, Any],
        output_directory: Path,
    ) -> Image.Image:
        """
        Load the MRI visualization produced by the existing
        BrainTumor-VLM pipeline.
        """

        segmentation = analysis_result.get(
            "segmentation",
            {},
        )

        if not isinstance(
            segmentation,
            dict,
        ):
            raise ValueError("Segmentation result is missing.")

        visualization = segmentation.get(
            "visualization",
            {},
        )

        if not isinstance(
            visualization,
            dict,
        ):
            raise ValueError("Segmentation visualization data is missing.")

        image_reference = visualization.get(
            "mri_image",
        )

        if not image_reference:
            raise ValueError("MRI image reference is missing.")

        image_path = Path(
            str(image_reference),
        )

        if not image_path.is_absolute():
            image_path = output_directory / image_path

        image_path = image_path.resolve()

        if not image_path.exists():
            raise FileNotFoundError(f"MRI image not found: {image_path}")

        return MRIVLMInputService.load_existing_image(
            image_path,
        )

    # ==============================================================
    # CONTEXT
    # ==============================================================

    @classmethod
    def _build_context(
        cls,
        analysis_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Build the complete MedGemma evidence context.
        """

        context = MedGemmaContextBuilder.build(
            analysis_result,
        )

        context = SwinMedGemmaIntegration.add_to_medgemma_context(
            analysis_result,
            context,
        )

        context = UNetMedGemmaIntegration.add_to_medgemma_context(
            analysis_result,
            context,
        )

        context = GradCAMMedGemmaIntegration.add_to_medgemma_context(
            analysis_result,
            context,
        )

        return context

    # ==============================================================
    # EVIDENCE VALIDATION
    # ==============================================================

    @staticmethod
    def _validate_evidence(
        analysis_result: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate both the original analysis result and the
        constructed MedGemma context.
        """

        validation = MedGemmaEvidenceValidator.validate_analysis_result(
            analysis_result,
            context,
        )

        if not isinstance(
            validation,
            dict,
        ):
            raise ValueError("Evidence validator returned an invalid result.")

        if validation.get("valid") is not True:
            errors = validation.get(
                "errors",
                [],
            )

            if not isinstance(
                errors,
                list,
            ):
                errors = [str(errors)]

            raise ValueError(
                "MedGemma evidence validation failed: "
                + "; ".join(str(error) for error in errors)
            )

        return validation

    # ==============================================================
    # PROMPT
    # ==============================================================

    @staticmethod
    def _build_prompt(
        context: Dict[str, Any],
    ) -> str:
        """
        Build the controlled clinical prompt.
        """

        prompt = MedGemmaClinicalPromptBuilder.build(
            context,
        )

        if (
            not isinstance(
                prompt,
                str,
            )
            or not prompt.strip()
        ):
            raise ValueError("MedGemma clinical prompt is empty.")

        return prompt

    # ==============================================================
    # MEDGEMMA GENERATION
    # ==============================================================

    @staticmethod
    def _generate_report(
        image: Image.Image,
        clinical_prompt: str,
    ) -> Dict[str, Any]:
        """
        Load MedGemma, generate the report and release GPU memory.

        IMPORTANT:
        Generation configuration is intentionally unchanged.
        """

        service = MedGemmaService()

        try:
            service.load()

            generation_result = service.generate_brain_mri_report(
                image=image,
                clinical_prompt=clinical_prompt,
                max_new_tokens=512,
            )

            if not isinstance(
                generation_result,
                dict,
            ):
                raise ValueError("MedGemma generation returned an invalid result.")

            if generation_result.get("success") is not True:
                raise RuntimeError("MedGemma report generation failed.")

            report_text = generation_result.get(
                "report",
                "",
            )

            if (
                not isinstance(
                    report_text,
                    str,
                )
                or not report_text.strip()
            ):
                raise RuntimeError("MedGemma returned an empty report.")

            return generation_result

        finally:
            service.unload()

    # ==============================================================
    # REPORT TEXT NORMALIZATION
    # ==============================================================

    @classmethod
    def _normalize_report_text(
        cls,
        report_text: str,
    ) -> str:
        """
        Normalize MedGemma report headings before parsing.

        Handles:

            ### FINDINGS
            **FINDINGS**
            1. FINDINGS
            FINDINGS:
            AI-ASSISSTED IMPRESSON
            QUANTITATVE ANALYSIS

        Only heading lines are modified.

        Report body content is NOT globally rewritten.
        """

        if not isinstance(
            report_text,
            str,
        ):
            raise ValueError("MedGemma report text must be a string.")

        normalized = report_text.strip()

        if not normalized:
            raise ValueError("MedGemma report text is empty.")

        # ----------------------------------------------------------
        # Normalize line endings
        # ----------------------------------------------------------

        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

        # ----------------------------------------------------------
        # Process line by line.
        #
        # This is deliberately safer than global replacements.
        # ----------------------------------------------------------

        lines = normalized.split("\n")
        output_lines = []

        for line in lines:

            stripped = line.strip()

            # ------------------------------------------------------
            # Remove markdown / numbering around a possible heading
            #
            # Examples:
            #
            # ### FINDINGS
            # **FINDINGS**
            # 1. FINDINGS
            # 2) FINDINGS
            #
            # ------------------------------------------------------

            candidate = re.sub(
                r"^[#\s]*",
                "",
                stripped,
            )

            candidate = re.sub(
                r"^\d+[.)]\s*",
                "",
                candidate,
            )

            candidate = re.sub(
                r"^\*\*",
                "",
                candidate,
            )

            candidate = re.sub(
                r"\*\*$",
                "",
                candidate,
            )

            candidate = candidate.strip()

            # ------------------------------------------------------
            # Remove trailing colon for heading comparison.
            # ------------------------------------------------------

            candidate_without_colon = candidate.rstrip(":").strip()

            candidate_upper = candidate_without_colon.upper()

            # ------------------------------------------------------
            # Exact / known typo heading normalization.
            # ------------------------------------------------------

            if candidate_upper in cls.REPORT_HEADING_ALIASES:

                corrected_heading = cls.REPORT_HEADING_ALIASES[candidate_upper]

                output_lines.append(corrected_heading)

                continue

            # ------------------------------------------------------
            # Handle heading followed by content on the same line.
            #
            # Example:
            #
            # FINDINGS: A tumor is identified.
            #
            # becomes:
            #
            # FINDINGS
            #
            # A tumor is identified.
            # ------------------------------------------------------

            matched_inline = False

            for alias, corrected_heading in cls.REPORT_HEADING_ALIASES.items():

                alias_upper = alias.upper()

                # Colon-separated heading
                colon_prefix = alias_upper + ":"

                if candidate_upper.startswith(colon_prefix):
                    remainder = candidate[len(colon_prefix) :].strip()

                    output_lines.append(corrected_heading)

                    if remainder:
                        output_lines.append("")
                        output_lines.append(remainder)

                    matched_inline = True
                    break

                # Space-separated heading
                space_prefix = alias_upper + " "

                if candidate_upper.startswith(space_prefix):
                    remainder = candidate[len(space_prefix) :].strip()

                    # Only treat this as an inline heading when
                    # there is actual content after the heading.
                    if remainder:
                        output_lines.append(corrected_heading)
                        output_lines.append("")
                        output_lines.append(remainder)

                        matched_inline = True
                        break

            if matched_inline:
                continue

            # ------------------------------------------------------
            # Normal line.
            # ------------------------------------------------------

            output_lines.append(line)

        normalized = "\n".join(output_lines)

        # ----------------------------------------------------------
        # Second pass:
        #
        # MedGemma can occasionally put a known misspelled heading
        # after Markdown symbols on a line in an unusual format.
        #
        # Normalize ONLY standalone heading lines.
        # ----------------------------------------------------------

        final_lines = []

        for line in normalized.split("\n"):

            stripped = line.strip()

            # Remove surrounding markdown emphasis.
            candidate = stripped

            candidate = re.sub(
                r"^#+\s*",
                "",
                candidate,
            )

            candidate = re.sub(
                r"^\*\*",
                "",
                candidate,
            )

            candidate = re.sub(
                r"\*\*$",
                "",
                candidate,
            )

            candidate = re.sub(
                r"^\d+[.)]\s*",
                "",
                candidate,
            )

            candidate = candidate.strip().rstrip(":").strip()

            candidate_upper = candidate.upper()

            if candidate_upper in cls.REPORT_HEADING_ALIASES:
                final_lines.append(cls.REPORT_HEADING_ALIASES[candidate_upper])
            else:
                final_lines.append(line)

        normalized = "\n".join(final_lines)

        # ----------------------------------------------------------
        # Collapse excessive blank lines.
        # ----------------------------------------------------------

        normalized = re.sub(
            r"\n{3,}",
            "\n\n",
            normalized,
        )

        return normalized.strip()

    # ==============================================================
    # REPORT PARSING
    # ==============================================================

    @classmethod
    def _parse_report(
        cls,
        report_text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Convert MedGemma raw text into the structured report schema.
        """

        normalized_report_text = cls._normalize_report_text(
            report_text,
        )

        print()
        print("=" * 70)
        print("MEDGEMMA NORMALIZED REPORT")
        print("=" * 70)
        print(normalized_report_text)
        print("=" * 70)

        # ----------------------------------------------------------
        # Diagnostic heading check AFTER normalization.
        #
        # This is important: we want to know what the parser will
        # actually receive.
        # ----------------------------------------------------------

        upper_text = normalized_report_text.upper()

        found_headings = [
            heading for heading in cls.REPORT_HEADINGS if heading in upper_text
        ]

        print()
        print("=" * 70)
        print("MEDGEMMA NORMALIZED HEADING CHECK")
        print("=" * 70)
        print(
            f"Found sections: " f"{len(found_headings)}/" f"{len(cls.REPORT_HEADINGS)}"
        )

        for heading in cls.REPORT_HEADINGS:

            if heading in found_headings:
                print(f"[OK] {heading}")
            else:
                print(f"[MISSING] {heading}")

        print("=" * 70)

        # ----------------------------------------------------------
        # Existing parser remains unchanged.
        # ----------------------------------------------------------

        report = MedGemmaReportOutputParser.parse(
            normalized_report_text,
            source_context=context,
        )

        if not isinstance(
            report,
            dict,
        ):
            raise ValueError("MedGemma report parser returned an invalid result.")

        return report

    # ==============================================================
    # REPORT VALIDATION
    # ==============================================================

    @staticmethod
    def _validate_report(
        report: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate:

        1. Report schema
        2. Quantitative fields
        3. Grad-CAM consistency
        4. Hallucination control
        """

        validation = MedGemmaReportValidator.validate_report(
            report,
            context,
        )

        if not isinstance(
            validation,
            dict,
        ):
            raise ValueError("MedGemma report validator returned an invalid result.")

        if validation.get("valid") is not True:

            errors = validation.get(
                "errors",
                [],
            )

            if not isinstance(
                errors,
                list,
            ):
                errors = [str(errors)]

            raise ValueError(
                "MedGemma report validation failed: "
                + "; ".join(str(error) for error in errors)
            )

        return validation

    # ==============================================================
    # REPORT PERSISTENCE
    # ==============================================================

    @staticmethod
    def _persist_report(
        report: Dict[str, Any],
        output_directory: Path,
        validation_result: Dict[str, Any],
    ) -> Path:
        """
        Persist the validated report to report.json.
        """

        return MedGemmaReportPersistence.save_report(
            report=report,
            output_directory=output_directory,
            validation_result=validation_result,
        )

    # ==============================================================
    # MAIN PIPELINE
    # ==============================================================

    @classmethod
    def run(
        cls,
        analysis_result: Dict[str, Any],
        output_directory: str | Path,
    ) -> Dict[str, Any]:
        """
        Execute the complete MedGemma backend integration.
        """

        if not isinstance(
            analysis_result,
            dict,
        ):
            raise ValueError("analysis_result must be a dictionary.")

        output_directory = Path(
            output_directory,
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------------
        # 1. Classification check
        # ----------------------------------------------------------

        classification = analysis_result.get(
            "classification",
            {},
        )

        if not isinstance(
            classification,
            dict,
        ):
            raise ValueError("Classification result is missing.")

        tumor_type = classification.get(
            "tumor_type",
        )

        if isinstance(
            tumor_type,
            str,
        ):
            tumor_type = tumor_type.strip().upper()

        status = classification.get(
            "status",
        )

        # ----------------------------------------------------------
        # No-tumor case
        # ----------------------------------------------------------

        if status == "no_tumor_detected":

            return {
                "available": False,
                "success": True,
                "skipped": True,
                "reason": ("No tumor detected by the " "Swin Transformer."),
            }

        # ----------------------------------------------------------
        # Tumor class validation
        # ----------------------------------------------------------

        if tumor_type not in cls.SUPPORTED_TUMOR_CLASSES:

            raise ValueError("Unsupported tumor type for MedGemma: " f"{tumor_type}")

        # ----------------------------------------------------------
        # 2. Build evidence context
        # ----------------------------------------------------------

        context = cls._build_context(
            analysis_result,
        )

        # ----------------------------------------------------------
        # 3. Validate evidence
        # ----------------------------------------------------------

        evidence_validation = cls._validate_evidence(
            analysis_result,
            context,
        )

        # ----------------------------------------------------------
        # 4. Prepare MRI input
        # ----------------------------------------------------------

        image = cls._load_mri_image(
            analysis_result,
            output_directory,
        )

        # ----------------------------------------------------------
        # 5. Build clinical prompt
        # ----------------------------------------------------------

        clinical_prompt = cls._build_prompt(
            context,
        )

        # ----------------------------------------------------------
        # 6. Generate report
        # ----------------------------------------------------------

        generation_result = cls._generate_report(
            image=image,
            clinical_prompt=clinical_prompt,
        )

        report_text = generation_result.get(
            "report",
        )

        if not report_text:
            raise RuntimeError("MedGemma did not return report text.")

        # ----------------------------------------------------------
        # 7. Parse structured report
        # ----------------------------------------------------------

        report = cls._parse_report(
            report_text,
            context,
        )

        # ----------------------------------------------------------
        # 8. Validate report
        # ----------------------------------------------------------

        validation_result = cls._validate_report(
            report,
            context,
        )

        # ----------------------------------------------------------
        # 9. Persist validated report
        # ----------------------------------------------------------

        report_path = cls._persist_report(
            report,
            output_directory,
            validation_result,
        )

        # ----------------------------------------------------------
        # 10. Return backend integration result
        # ----------------------------------------------------------

        return {
            "available": True,
            "success": True,
            "skipped": False,
            "model": generation_result.get(
                "model",
                MedGemmaService.MODEL_ID,
            ),
            "report": report,
            "report_text": report_text,
            "report_path": str(
                report_path,
            ),
            "validation": validation_result,
            "evidence_validation": evidence_validation,
        }


# ==============================================================
# Backward-compatible helper
# ==============================================================


def run_medgemma_backend_integration(
    analysis_result: Dict[str, Any],
    output_directory: str | Path,
) -> Dict[str, Any]:
    """
    Convenience wrapper for the complete MedGemma pipeline.
    """

    return MedGemmaBackendIntegration.run(
        analysis_result=analysis_result,
        output_directory=output_directory,
    )
