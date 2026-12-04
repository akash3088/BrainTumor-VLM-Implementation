"""
6.14 Report Schema Test
"""

from backend.services.medgemma_report_schema import (
    MedGemmaReportSchema,
)


def main():

    print("=" * 70)
    print("6.14 REPORT SCHEMA TEST")
    print("=" * 70)

    # --------------------------------------------------------------
    # 1. Create schema
    # --------------------------------------------------------------

    print()
    print("[1/5] Creating Brain MRI report schema...")

    report = (
        MedGemmaReportSchema.create_empty_schema()
    )

    if not isinstance(report, dict):
        raise RuntimeError(
            "Report schema is not a dictionary."
        )

    print(
        "PASS - Report schema created."
    )

    # --------------------------------------------------------------
    # 2. Validate report type
    # --------------------------------------------------------------

    print()
    print("[2/5] Validating report type...")

    if report.get(
        "report_type"
    ) != (
        "AI-Assisted Brain MRI Analysis Report"
    ):

        raise RuntimeError(
            "Incorrect report type."
        )

    print(
        "PASS - Brain MRI report type validated."
    )

    # --------------------------------------------------------------
    # 3. Validate required sections
    # --------------------------------------------------------------

    print()
    print(
        "[3/5] Validating required report sections..."
    )

    expected_sections = {
        "findings",
        "ai_assisted_impression",
        "quantitative_analysis",
        "explainability",
        "limitations",
    }

    for section in expected_sections:

        if section not in report:

            raise RuntimeError(
                f"Missing report section: "
                f"{section}"
            )

        print(
            f"PASS - {section}"
        )

    # --------------------------------------------------------------
    # 4. Validate quantitative structure
    # --------------------------------------------------------------

    print()
    print(
        "[4/5] Validating quantitative analysis structure..."
    )

    quantitative = report[
        "quantitative_analysis"
    ]

    expected_quantitative_fields = {
        "predicted_tumor_type",
        "classification_confidence_percent",
        "tumor_area_mm2",
        "tumor_area_percent",
        "approximate_slice_volume_cm3",
        "approximate_location",
        "predicted_tumor_slices",
        "total_slices",
        "primary_slice_index",
    }

    for field in (
        expected_quantitative_fields
    ):

        if field not in quantitative:

            raise RuntimeError(
                f"Missing quantitative field: "
                f"{field}"
            )

        print(
            f"PASS - {field}"
        )

    # --------------------------------------------------------------
    # 5. Validate complete schema
    # --------------------------------------------------------------

    print()
    print(
        "[5/5] Validating complete schema..."
    )

    validation = (
        MedGemmaReportSchema.validate(
            report
        )
    )

    if not validation["valid"]:

        for error in validation["errors"]:
            print(
                f"ERROR - {error}"
            )

        raise RuntimeError(
            "Report schema validation failed."
        )

    print(
        "PASS - Complete report schema validated."
    )

    print(
        f"PASS - Schema version: "
        f"{validation['schema_version']}"
    )

    print()
    print("=" * 70)
    print("6.14 REPORT SCHEMA TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()