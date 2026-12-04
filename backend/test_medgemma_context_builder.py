"""
6.9 Analysis Context Builder Test

Validates that the existing BrainTumor-VLM result is
converted into structured MedGemma context.

No model inference is performed.
"""

import json
from pathlib import Path


from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)


def find_latest_result():

    studies_root = Path("backend") / "uploads" / "studies"

    if not studies_root.exists():
        raise FileNotFoundError(f"Studies directory not found: " f"{studies_root}")

    result_files = list(studies_root.glob("*/output/result.json"))

    if not result_files:
        raise FileNotFoundError("No result.json found in study outputs.")

    return max(
        result_files,
        key=lambda path: path.stat().st_mtime,
    )


def main():

    print("=" * 70)
    print("6.9 ANALYSIS CONTEXT BUILDER TEST")
    print("=" * 70)

    # ========================================================
    # LOAD RESULT
    # ========================================================

    result_path = find_latest_result()

    print(f"\nUsing result:")

    print(f"  {result_path}")

    with open(
        result_path,
        "r",
        encoding="utf-8",
    ) as file:

        analysis_result = json.load(file)

    print("\nPASS - Existing analysis result loaded.")

    # ========================================================
    # BUILD CONTEXT
    # ========================================================

    print("\n[1/5] Building structured context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    if not isinstance(
        context,
        dict,
    ):
        raise RuntimeError("Context builder did not return a dictionary.")

    print("PASS - Context dictionary created.")

    # ========================================================
    # REQUIRED SECTIONS
    # ========================================================

    print("\n[2/5] Validating context sections...")

    required_sections = [
        "task",
        "study",
        "classification",
        "segmentation",
        "tumor_analysis",
        "gradcam",
        "visualizations",
        "evidence_policy",
    ]

    for section in required_sections:

        if section not in context:
            raise RuntimeError(f"Missing context section: {section}")

        print(f"PASS - {section}")

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    print("\n[3/5] Validating classification evidence...")

    classification = context["classification"]

    print("\nDEBUG classification context:")
    print(classification)

    print("\nDEBUG raw analysis result keys:")
    print(list(analysis_result.keys()))

    print("\nDEBUG raw tumor_type:")
    print(repr(analysis_result.get("tumor_type")))
    print("\nDEBUG segmentation:")
    print(analysis_result.get("segmentation"))

    print("\nDEBUG gradcam:")
    print(analysis_result.get("gradcam"))

    if not classification.get("predicted_tumor_type"):
        raise RuntimeError("Predicted tumor type missing.")

    if classification.get("confidence_percent") is None:
        raise RuntimeError("Classification confidence missing.")

    if not isinstance(
        classification.get("probabilities", {}),
        dict,
    ):
        raise RuntimeError("Classification probabilities invalid.")

    print(f"Predicted tumor type: " f"{classification['predicted_tumor_type']}")

    print(f"Confidence: " f"{classification['confidence_percent']}")

    print("PASS - Classification evidence validated.")

    # ========================================================
    # SEGMENTATION
    # ========================================================

    print("\n[4/5] Validating segmentation and " "explainability evidence...")

    segmentation = context["segmentation"]

    tumor_analysis = context["tumor_analysis"]

    gradcam = context["gradcam"]

    if not segmentation.get("available"):
        raise RuntimeError("Segmentation evidence is unavailable.")

    if not tumor_analysis.get("available"):
        raise RuntimeError("Tumor analysis evidence is unavailable.")

    if not gradcam.get("available"):
        raise RuntimeError("Grad-CAM evidence is unavailable.")

    print("PASS - Segmentation evidence present.")

    print("PASS - Tumor measurements present.")

    print("PASS - Grad-CAM evidence present.")

    # --------------------------------------------------------------
    # Evidence policy
    # --------------------------------------------------------------

    policy = context["evidence_policy"]

    if policy.get("allow_unobserved_imaging_findings") is not False:
        raise RuntimeError(
            "Unverified findings policy is invalid."
        )

    print(
        "PASS - Unverified findings are explicitly prohibited."
    )

    if policy.get("allow_external_clinical_facts") is not False:
        raise RuntimeError(
            "External clinical facts policy is invalid."
        )

    print(
        "PASS - External clinical facts are explicitly prohibited."
    )

    if policy.get("allow_patient_history_invention") is not False:
        raise RuntimeError(
            "Patient history invention policy is invalid."
        )

    print(
        "PASS - Patient history invention is explicitly prohibited."
    )

    if policy.get("allow_symptom_invention") is not False:
        raise RuntimeError(
            "Symptom invention policy is invalid."
        )

    print(
        "PASS - Symptom invention is explicitly prohibited."
    )

    if policy.get("allow_histopathology_claim") is not False:
        raise RuntimeError(
            "Histopathology claim policy is invalid."
        )

    print(
        "PASS - Histopathology claims are explicitly prohibited."
    )

    if policy.get("allow_definitive_diagnosis_claim") is not False:
        raise RuntimeError(
            "Definitive diagnosis claim policy is invalid."
        )

    print(
        "PASS - Definitive diagnosis claims are explicitly prohibited."
    )

    print("PASS - Evidence policy validated.")

    # ========================================================
    # DISPLAY STRUCTURE
    # ========================================================

    print("\nStructured context:")

    print(
        json.dumps(
            context,
            indent=2,
            ensure_ascii=False,
        )
    )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 70)
    print("6.9 ANALYSIS CONTEXT BUILDER TEST PASSED")
    print("=" * 70)

    print("\n6.9 CHECKLIST")
    print("✓ Existing analysis result loaded")
    print("✓ Structured context created")
    print("✓ Study context extracted")
    print("✓ Swin classification evidence extracted")
    print("✓ Classification confidence extracted")
    print("✓ U-Net segmentation evidence extracted")
    print("✓ Tumor measurements extracted")
    print("✓ Grad-CAM evidence extracted")
    print("✓ Visualization references extracted")
    print("✓ Evidence policy included")
    print("✓ No MedGemma inference performed")
    print("\n6.9 is ready to be marked COMPLETE.")
    print("=" * 70)


if __name__ == "__main__":
    main()
