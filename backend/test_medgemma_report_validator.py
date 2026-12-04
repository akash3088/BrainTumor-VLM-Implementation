"""
Phase 6.19 Report Validation Test
"""

from backend.services.medgemma_context import MedGemmaContextBuilder
from backend.services.medgemma_report_output import MedGemmaReportOutputParser
from backend.services.medgemma_report_validator import (
    MedGemmaReportValidator,
)


def build_test_context():
    return {
        "classification": {
            "source": "Swin Transformer",
            "predicted_tumor_type": "GLI",
            "confidence_percent": 92.39470362663269,
            "probabilities": {
                "GLI": 0.9239470362663269,
                "MEN": 0.07602676004171371,
                "PIT": 2.6150690246140584e-05,
            },
            "total_slices": 155,
        },
        "segmentation": {
            "source": "Unified U-Net",
            "model": "Unified U-Net",
            "dataset": "BRATS",
            "input_modality_count": 4,
            "total_slices": 155,
            "predicted_tumor_slices": 130,
            "primary_slice_index": 73,
        },
        "tumor_analysis": {
            "measurements": {
                "tumor_area_mm2": 3508.0,
                "tumor_area_percent": 5.352783203125,
                "approximate_slice_volume_cm3": 3.508,
                "approximate_location": "upper-center",
                "tumor_area_pixels": 3508,
                "slice_thickness_mm": 1.0,
                "pixel_area_mm2": 1.0,
            },
        },
        "gradcam": {
            "available": True,
            "model": "Swin Transformer + Grad-CAM",
            "target_class": "GLI",
            "predicted_class": "GLI",
            "confidence_percent": 99.99898672103882,
            "slice_index": 73,
            "slice_number": 74,
        },
        "evidence_policy": {
            "system_generated_evidence_only": True,
            "allow_patient_demographics": False,
            "allow_symptoms": False,
            "allow_treatment_recommendations": False,
            "allow_unobserved_imaging_findings": False,
            "allow_histopathology_claims": False,
            "allow_patient_history_invention": False,
            "allow_unsupported_clinical_findings": False,
            "allow_gradcam_as_independent_clinical_finding": False,
        },
    }


def build_valid_report():
    return {
        "report_type": "AI-Assisted Brain MRI Analysis Report",
        "schema_version": "1.0",
        "findings": (
            "A tumor is identified in the upper-center region " "of the brain."
        ),
        "ai_assisted_impression": ("The tumor category is an AI-generated prediction."),
        "quantitative_analysis": {
            "predicted_tumor_type": "GLI",
            "classification_confidence_percent": 92.39,
            "tumor_area_mm2": 3508.0,
            "tumor_area_percent": 5.35,
            "approximate_slice_volume_cm3": 3.508,
            "approximate_location": "upper-center",
            "predicted_tumor_slices": 130,
            "total_slices": 155,
            "primary_slice_index": 73,
        },
        "explainability": {
            "available": True,
            "target_class": "GLI",
            "confidence_percent": 99.99898672103882,
            "slice_number": 74,
            "description": (
                "Grad-CAM highlights image regions contributing "
                "to the GLI prediction."
            ),
        },
        "limitations": (
            "This report is AI-assisted and based only on "
            "the supplied model outputs. Histopathological "
            "confirmation cannot be established from the "
            "provided evidence."
        ),
    }


def main():
    print("=" * 70)
    print("6.19 REPORT VALIDATION TEST")
    print("=" * 70)

    context = build_test_context()
    report = build_valid_report()

    print("\n[1/5] Validating complete report...")
    result = MedGemmaReportValidator.validate_report(
        report,
        context,
    )

    assert result["valid"] is True
    print("PASS - Complete report accepted.")

    print("\n[2/5] Testing invalid tumor class...")
    invalid_class = build_valid_report()
    invalid_class["quantitative_analysis"]["predicted_tumor_type"] = "UNKNOWN"

    try:
        MedGemmaReportValidator.validate_report(
            invalid_class,
            context,
        )
        raise AssertionError("Invalid tumor class was not rejected.")
    except ValueError:
        print("PASS - Invalid tumor class rejected.")

    print("\n[3/5] Testing invalid quantitative value...")
    invalid_value = build_valid_report()
    invalid_value["quantitative_analysis"]["classification_confidence_percent"] = 140.0

    try:
        MedGemmaReportValidator.validate_report(
            invalid_value,
            context,
        )
        raise AssertionError("Invalid confidence was not rejected.")
    except ValueError:
        print("PASS - Invalid quantitative value rejected.")

    print("\n[4/5] Testing Grad-CAM inconsistency...")
    invalid_gradcam = build_valid_report()
    invalid_gradcam["explainability"]["target_class"] = "MEN"

    try:
        MedGemmaReportValidator.validate_report(
            invalid_gradcam,
            context,
        )
        raise AssertionError("Grad-CAM inconsistency was not rejected.")
    except ValueError:
        print("PASS - Grad-CAM inconsistency rejected.")

    print("\n[5/5] Testing unsupported clinical claim...")
    unsafe_report = build_valid_report()
    unsafe_report["findings"] += " There is significant edema and midline shift."

    try:
        MedGemmaReportValidator.validate_report(
            unsafe_report,
            context,
        )
        raise AssertionError("Unsupported clinical claim was not rejected.")
    except ValueError:
        print("PASS - Unsupported clinical claim rejected.")

    print("\n" + "=" * 70)
    print("6.19 REPORT VALIDATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
