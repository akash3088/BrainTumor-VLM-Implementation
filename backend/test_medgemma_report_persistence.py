"""
Phase 6.20 Report Persistence Test
"""

import json
import shutil
import tempfile
from pathlib import Path

from backend.services.medgemma_report_persistence import (
    MedGemmaReportPersistence,
)


def build_test_report():

    return {
        "report_type": ("AI-Assisted Brain MRI Analysis Report"),
        "schema_version": "1.0",
        "findings": (
            "A tumor is identified in the " "upper-center region of the brain."
        ),
        "ai_assisted_impression": (
            "The tumor category is an " "AI-generated prediction."
        ),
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
                "Grad-CAM highlights image regions "
                "contributing to the GLI prediction."
            ),
        },
        "limitations": (
            "This report is AI-assisted and based "
            "only on the supplied model outputs."
        ),
    }


def main():

    print("=" * 70)
    print("6.20 REPORT PERSISTENCE TEST")
    print("=" * 70)

    temporary_directory = Path(tempfile.mkdtemp(prefix="brain_tumor_report_"))

    try:

        report = build_test_report()

        validation_result = {
            "valid": True,
            "schema_valid": True,
            "quantitative_fields_valid": True,
            "explainability_valid": True,
            "hallucination_control_valid": True,
        }

        # ----------------------------------------------------------
        # Test 1
        # ----------------------------------------------------------

        print("\n[1/5] Saving validated report...")

        report_path = MedGemmaReportPersistence.save_report(
            report,
            temporary_directory,
            validation_result,
        )

        assert report_path.exists()

        print("PASS - Report saved successfully.")

        # ----------------------------------------------------------
        # Test 2
        # ----------------------------------------------------------

        print("\n[2/5] Checking report filename...")

        assert report_path.name == "report.json"

        print("PASS - report.json created.")

        # ----------------------------------------------------------
        # Test 3
        # ----------------------------------------------------------

        print("\n[3/5] Loading persisted report...")

        persisted = MedGemmaReportPersistence.load_report(temporary_directory)

        assert isinstance(
            persisted,
            dict,
        )

        assert persisted["report"] == report

        print("PASS - Persisted report loaded correctly.")

        # ----------------------------------------------------------
        # Test 4
        # ----------------------------------------------------------

        print("\n[4/5] Checking persisted JSON structure...")

        with report_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            raw_data = json.load(file)

        assert "report" in raw_data
        assert "schema_version" in raw_data
        assert "validation" in raw_data
        assert "metadata" in raw_data

        assert raw_data["validation"]["valid"] is True

        print("PASS - Persisted JSON structure valid.")

        # ----------------------------------------------------------
        # Test 5
        # ----------------------------------------------------------

        print("\n[5/5] Testing invalid report persistence...")

        invalid_report = {}

        try:

            MedGemmaReportPersistence.save_report(
                invalid_report,
                temporary_directory,
                {
                    "valid": False,
                },
            )

            raise AssertionError("Invalid report was persisted.")

        except ValueError:

            print("PASS - Invalid report rejected.")

        print("\n" + "=" * 70)

        print("6.20 REPORT PERSISTENCE TEST PASSED")

        print("=" * 70)

    finally:

        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()
