"""
6.17 Report Output Structure Test
"""

from backend.services.medgemma_report_output import (
    MedGemmaReportOutputParser,
)

from backend.services.medgemma_report_schema import (
    MedGemmaReportSchema,
)

SAMPLE_REPORT = """
FINDINGS

A tumor is identified in the upper-center region
of the brain.

AI-ASSISTED IMPRESSION

The tumor category is an AI-generated prediction.

QUANTITATIVE ANALYSIS

Predicted tumor category: GLI
Classification confidence: 92.39%
Tumor area: 3508.0 mm2
Tumor area percentage: 5.35%
Approximate slice volume: 3.508 cm3
Approximate location: upper-center

EXPLAINABILITY

The Grad-CAM visualization indicates regions
contributing to the GLI prediction.

LIMITATIONS

This report is AI-assisted and based only on the
supplied model outputs.
"""


def main():

    print("=" * 70)
    print("6.17 REPORT OUTPUT STRUCTURE TEST")
    print("=" * 70)

    # --------------------------------------------------------------
    # 1. Parse raw report
    # --------------------------------------------------------------

    print()
    print("[1/4] Parsing raw MedGemma report...")

    report = MedGemmaReportOutputParser.parse(SAMPLE_REPORT)

    print("PASS - Raw report parsed.")

    # --------------------------------------------------------------
    # 2. Validate sections
    # --------------------------------------------------------------

    print()
    print("[2/4] Validating structured sections...")

    required_sections = [
        "findings",
        "ai_assisted_impression",
        "quantitative_analysis",
        "explainability",
        "limitations",
    ]

    for section in required_sections:

        if section not in report:
            raise RuntimeError(f"Missing section: {section}")

        print(f"PASS - {section}")

    # --------------------------------------------------------------
    # 3. Validate quantitative values
    # --------------------------------------------------------------

    print()
    print("[3/4] Validating quantitative values...")

    quantitative = report["quantitative_analysis"]

    expected_values = {
        "predicted_tumor_type": "GLI",
        "classification_confidence_percent": 92.39,
        "tumor_area_mm2": 3508.0,
        "tumor_area_percent": 5.35,
        "approximate_slice_volume_cm3": 3.508,
        "approximate_location": "upper-center",
    }

    for key, expected in expected_values.items():

        actual = quantitative.get(key)

        if actual != expected:
            raise RuntimeError(f"{key}: expected " f"{expected}, got {actual}")

        print(f"PASS - {key}: {actual}")

    # --------------------------------------------------------------
    # 4. Validate final schema
    # --------------------------------------------------------------

    print()
    print("[4/4] Validating final report schema...")

    validation = MedGemmaReportSchema.validate(report)

    if not validation["valid"]:

        for error in validation["errors"]:
            print(f"ERROR - {error}")

        raise RuntimeError("Structured report failed schema validation.")

    print("PASS - Structured report matches " "6.14 schema.")

    print()
    print("=" * 70)
    print("6.17 REPORT OUTPUT STRUCTURE TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
