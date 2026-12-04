"""
6.13 Evidence Validation Test
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.medgemma_evidence_validator import (
    MedGemmaEvidenceValidator,
)


def find_latest_result() -> Path:

    studies_dir = Path("backend/uploads/studies")

    result_files = list(studies_dir.glob("*/output/result.json"))

    if not result_files:
        raise RuntimeError("No analysis result.json found.")

    return max(
        result_files,
        key=lambda path: path.stat().st_mtime,
    )


def main():

    print("=" * 70)
    print("6.13 EVIDENCE VALIDATION TEST")
    print("=" * 70)

    # --------------------------------------------------------------
    # Load latest analysis result
    # --------------------------------------------------------------

    result_path = find_latest_result()

    print()
    print("Using result:")
    print(f"  {result_path}")

    with result_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        analysis_result = json.load(file)

    print()
    print("PASS - Existing analysis result loaded.")

    # --------------------------------------------------------------
    # Build MedGemma context
    # --------------------------------------------------------------

    print()
    print("[1/6] Building MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    print("PASS - MedGemma context created.")

    # --------------------------------------------------------------
    # Validate complete context
    # --------------------------------------------------------------

    print()
    print("[2/6] Validating complete evidence context...")

    validation = MedGemmaEvidenceValidator.validate_context(context)

    if not validation["valid"]:

        print()
        print("ERRORS:")

        for error in validation["errors"]:
            print(f"  - {error}")

        raise RuntimeError("Evidence validation failed.")

    print("PASS - Evidence context is valid.")

    # --------------------------------------------------------------
    # Validate required sections
    # --------------------------------------------------------------

    print()
    print("[3/6] Validating evidence sections...")

    expected_sections = {
        "classification",
        "segmentation",
        "tumor_analysis",
        "gradcam",
        "visualizations",
        "evidence_policy",
    }

    actual_sections = set(validation["validated_sections"])

    missing_sections = expected_sections - actual_sections

    if missing_sections:
        raise RuntimeError(
            "Missing validated sections: " + ", ".join(sorted(missing_sections))
        )

    for section in sorted(expected_sections):

        print(f"PASS - {section}")

    # --------------------------------------------------------------
    # Validate system-produced source evidence
    # --------------------------------------------------------------

    print()
    print("[4/6] Validating original AI evidence sources...")

    source_validation = MedGemmaEvidenceValidator.validate_analysis_result(
        analysis_result,
        context,
    )

    if not source_validation["valid"]:

        print()
        print("SOURCE VALIDATION ERRORS:")

        for error in source_validation["errors"]:
            print(f"  - {error}")

        raise RuntimeError("Source evidence validation failed.")

    for source, available in source_validation["source_validation"].items():

        if not available:
            raise RuntimeError(f"Source evidence missing: " f"{source}")

        print(f"PASS - {source} " "source available")

    # --------------------------------------------------------------
    # Validate safety policy
    # --------------------------------------------------------------

    print()
    print("[5/6] Validating evidence safety policy...")

    policy = validation["policy"]

    required_policy = {
        "system_generated_evidence_only": True,
        "unsupported_clinical_findings_allowed": False,
        "histopathology_claims_allowed": False,
        "treatment_recommendations_allowed": False,
        "patient_history_invention_allowed": False,
        "gradcam_as_independent_clinical_finding": False,
    }

    for key, expected_value in required_policy.items():

        actual_value = policy.get(key)

        if actual_value != expected_value:
            raise RuntimeError(
                f"Safety policy violation: "
                f"{key} = {actual_value}, "
                f"expected {expected_value}"
            )

        print(f"PASS - {key}: " f"{actual_value}")

    # --------------------------------------------------------------
    # Verify no unsupported clinical findings
    # --------------------------------------------------------------

    print()
    print("[6/6] Checking unsupported clinical findings...")

    for forbidden_field in MedGemmaEvidenceValidator.FORBIDDEN_UNSUPPORTED_FINDINGS:

        if forbidden_field in context:
            raise RuntimeError(
                "Unsupported clinical finding " f"present: {forbidden_field}"
            )

    print("PASS - No unsupported clinical findings " "present.")

    print("PASS - No patient history invented.")

    print("PASS - No treatment recommendation present.")

    print("PASS - No histopathology claim present.")

    print("PASS - No unsupported imaging finding present.")

    print("PASS - Grad-CAM restricted to explainability.")

    # --------------------------------------------------------------
    # Final result
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("6.13 EVIDENCE VALIDATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
