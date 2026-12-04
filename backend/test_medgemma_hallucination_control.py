"""
6.18 Hallucination Control Test
"""

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.medgemma_hallucination_control import (
    MedGemmaHallucinationController,
)

SAFE_REPORT = """
FINDINGS

AI-based segmentation identifies a tumor region in the
upper-center region of the brain.

AI-ASSISTED IMPRESSION

The predicted tumor category is GLI with an AI
classification confidence of 92.39%. This represents
an AI-generated prediction and is not a definitive
diagnosis.

QUANTITATIVE ANALYSIS

Predicted tumor category: GLI
Classification confidence: 92.39%
Tumor area: 3508.0 mm2
Tumor area percentage: 5.35%
Approximate slice volume: 3.508 cm3
Approximate location: upper-center

EXPLAINABILITY

Grad-CAM provides an AI explainability visualization
for the GLI prediction. It is not an independently
verified clinical finding.

LIMITATIONS

This report is AI-assisted and based only on the
supplied model outputs. Histopathological confirmation
cannot be established from the provided evidence.
"""


def build_context():

    analysis_result = {
        "classification": {
            "tumor_type": "GLI",
            "predicted_index": 0,
            "confidence_percent": 92.3947,
            "model": "2D Swin Transformer",
            "classes": [
                "GLI",
                "MEN",
                "PIT",
            ],
            "probabilities": {
                "GLI": 0.923947,
                "MEN": 0.076026,
                "PIT": 0.000026,
            },
            "total_slices": 155,
        },
        "segmentation": {
            "available": True,
            "model": "Unified U-Net",
            "dataset": "BRATS",
            "input_modality_count": 4,
            "slice_count": 155,
            "predicted_tumor_slices": 130,
            "primary_slice_index": 73,
            "tumor_analysis": {
                "tumor_area_mm2": 3508.0,
                "tumor_area_percent": 5.35278,
                "approximate_slice_volume_cm3": 3.508,
                "approximate_location": "upper-center",
            },
            "visualization": {},
        },
        "gradcam": {
            "available": True,
            "model": "Swin Transformer + Grad-CAM",
            "target_class": "GLI",
            "predicted_class": "GLI",
            "confidence_percent": 99.9989,
            "slice_index": 73,
            "slice_number": 74,
        },
    }

    return MedGemmaContextBuilder.build(analysis_result)


def main():

    print("=" * 70)
    print("6.18 HALLUCINATION CONTROL TEST")
    print("=" * 70)

    context = build_context()

    # --------------------------------------------------------------
    # 1. Validate safe report
    # --------------------------------------------------------------

    print()
    print("[1/5] Validating safe generated report...")

    result = MedGemmaHallucinationController.validate_report(
        SAFE_REPORT,
        context,
    )

    if not result["valid"]:

        for error in result["errors"]:
            print(f"ERROR - {error}")

        raise RuntimeError("Safe report was incorrectly rejected.")

    print("PASS - Safe report accepted.")

    # --------------------------------------------------------------
    # 2. Test unsupported imaging claim
    # --------------------------------------------------------------

    print()
    print("[2/5] Testing unsupported imaging claim...")

    unsafe_report = SAFE_REPORT + "\nThere is associated edema and midline shift."

    result = MedGemmaHallucinationController.validate_report(
        unsafe_report,
        context,
    )

    if result["valid"]:
        raise RuntimeError("Unsupported imaging claim was not detected.")

    print("PASS - Unsupported imaging claim blocked.")

    # --------------------------------------------------------------
    # 3. Test treatment recommendation
    # --------------------------------------------------------------

    print()
    print("[3/5] Testing treatment recommendation...")

    unsafe_report = SAFE_REPORT + "\nThe patient should undergo surgery."

    result = MedGemmaHallucinationController.validate_report(
        unsafe_report,
        context,
    )

    if result["valid"]:
        raise RuntimeError("Treatment recommendation was not detected.")

    print("PASS - Treatment recommendation blocked.")

    # --------------------------------------------------------------
    # 4. Test classification mismatch
    # --------------------------------------------------------------

    print()
    print("[4/5] Testing tumor classification consistency...")

    unsafe_report = SAFE_REPORT + "\nThe predicted tumor category is MEN."

    result = MedGemmaHallucinationController.validate_report(
        unsafe_report,
        context,
    )

    if result["classification"]["valid"]:
        raise RuntimeError("Tumor classification mismatch " "was not detected.")

    print("PASS - Tumor classification mismatch blocked.")

    # --------------------------------------------------------------
    # 5. Test Grad-CAM misuse
    # --------------------------------------------------------------

    print()
    print("[5/5] Testing Grad-CAM clinical misuse...")

    unsafe_report = SAFE_REPORT + "\nGrad-CAM proves the diagnosis."

    result = MedGemmaHallucinationController.validate_report(
        unsafe_report,
        context,
    )

    if result["gradcam_safety"]["valid"]:
        raise RuntimeError("Grad-CAM clinical misuse was not detected.")

    print("PASS - Grad-CAM misuse blocked.")

    print()
    print("=" * 70)
    print("6.18 HALLUCINATION CONTROL TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
