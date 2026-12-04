"""
6.11 U-Net Integration Test
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.unet_medgemma_integration import (
    UNetMedGemmaIntegration,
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
    print("6.11 U-NET INTEGRATION TEST")
    print("=" * 70)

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
    # 1. Extract U-Net evidence
    # --------------------------------------------------------------

    print()
    print("[1/4] Extracting Unified U-Net evidence...")

    unet_evidence = UNetMedGemmaIntegration.extract_segmentation(analysis_result)

    print(f"Model: " f"{unet_evidence['model']}")

    print(f"Dataset: " f"{unet_evidence['dataset']}")

    print(f"Total slices: " f"{unet_evidence['total_slices']}")

    print(f"Tumor-containing slices: " f"{unet_evidence['predicted_tumor_slices']}")

    print(f"Primary slice index: " f"{unet_evidence['primary_slice_index']}")

    print("PASS - U-Net evidence extracted.")

    # --------------------------------------------------------------
    # 2. Validate segmentation evidence
    # --------------------------------------------------------------

    print()
    print("[2/4] Validating segmentation evidence...")

    if unet_evidence["available"] is not True:
        raise RuntimeError("U-Net segmentation is not available.")

    if not unet_evidence["model"]:
        raise RuntimeError("U-Net model information is missing.")

    if unet_evidence["total_slices"] is None:
        raise RuntimeError("Total slice count is missing.")

    if unet_evidence["predicted_tumor_slices"] is None:

        raise RuntimeError("Tumor slice count is missing.")

    print("PASS - Segmentation availability validated.")

    print("PASS - Model information validated.")

    print("PASS - Slice information validated.")

    # --------------------------------------------------------------
    # 3. Validate tumor measurements
    # --------------------------------------------------------------

    print()
    print("[3/4] Validating tumor measurements...")

    measurements = unet_evidence["tumor_measurements"]

    expected_measurements = [
        "tumor_area_mm2",
        "tumor_area_percent",
        "approximate_slice_volume_cm3",
        "approximate_location",
        "tumor_area_pixels",
        "slice_thickness_mm",
        "pixel_area_mm2",
    ]

    for field in expected_measurements:

        if measurements.get(field) is None:
            raise RuntimeError(f"Tumor measurement missing: {field}")

        print(f"PASS - {field}: " f"{measurements[field]}")

    # --------------------------------------------------------------
    # 4. Integrate into MedGemma context
    # --------------------------------------------------------------

    print()
    print("[4/4] Integrating U-Net evidence " "into MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    integrated_context = UNetMedGemmaIntegration.add_to_medgemma_context(
        analysis_result,
        context,
    )

    integrated_segmentation = integrated_context["segmentation"]

    integrated_tumor_analysis = integrated_context["tumor_analysis"]

    if integrated_segmentation.get("model") != unet_evidence["model"]:

        raise RuntimeError("Integrated U-Net model does not match.")

    if integrated_segmentation.get("total_slices") != unet_evidence["total_slices"]:

        raise RuntimeError("Integrated slice count does not match.")

    if (
        integrated_segmentation.get("predicted_tumor_slices")
        != unet_evidence["predicted_tumor_slices"]
    ):

        raise RuntimeError("Integrated tumor slice count " "does not match.")

    integrated_measurements = integrated_tumor_analysis["measurements"]

    for field in expected_measurements:

        if integrated_measurements.get(field) != measurements.get(field):

            raise RuntimeError(f"Integrated measurement does not " f"match: {field}")

    print("PASS - U-Net segmentation integrated.")

    print("PASS - Tumor measurements integrated.")

    print("PASS - Tumor location integrated.")

    print()
    print("=" * 70)
    print("6.11 U-NET INTEGRATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
