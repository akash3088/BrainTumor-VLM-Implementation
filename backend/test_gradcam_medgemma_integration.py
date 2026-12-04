"""
6.12 Grad-CAM Integration Test
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.gradcam_medgemma_integration import (
    GradCAMMedGemmaIntegration,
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
    print("6.12 GRAD-CAM INTEGRATION TEST")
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
    # 1. Extract Grad-CAM evidence
    # --------------------------------------------------------------

    print()
    print("[1/4] Extracting Grad-CAM evidence...")

    gradcam_evidence = GradCAMMedGemmaIntegration.extract_gradcam(analysis_result)

    print(f"Target class: " f"{gradcam_evidence['target_class']}")

    print(f"Predicted class: " f"{gradcam_evidence['predicted_class']}")

    print(f"Confidence: " f"{gradcam_evidence['confidence_percent']}")

    print(f"Slice index: " f"{gradcam_evidence['slice_index']}")

    print(f"Slice number: " f"{gradcam_evidence['slice_number']}")

    print("PASS - Grad-CAM evidence extracted.")

    # --------------------------------------------------------------
    # 2. Validate explainability evidence
    # --------------------------------------------------------------

    print()
    print("[2/4] Validating Grad-CAM evidence...")

    if gradcam_evidence["available"] is not True:
        raise RuntimeError("Grad-CAM is not available.")

    if not gradcam_evidence["target_class"]:
        raise RuntimeError("Grad-CAM target class is missing.")

    if not gradcam_evidence["predicted_class"]:
        raise RuntimeError("Grad-CAM predicted class is missing.")

    confidence = gradcam_evidence["confidence_percent"]

    if not 0.0 <= confidence <= 100.0:
        raise RuntimeError("Invalid Grad-CAM confidence.")

    if gradcam_evidence["slice_index"] is None:

        raise RuntimeError("Grad-CAM slice index is missing.")

    print("PASS - Grad-CAM availability validated.")

    print("PASS - Target class validated.")

    print("PASS - Confidence validated.")

    print("PASS - Slice information validated.")

    # --------------------------------------------------------------
    # 3. Validate visualization references
    # --------------------------------------------------------------

    print()
    print("[3/4] Validating Grad-CAM visualizations...")

    visualizations = gradcam_evidence["visualizations"]

    expected_visualizations = [
        "heatmap",
        "overlay",
        "tumor_focused_heatmap",
        "tumor_focused_overlay",
    ]

    for name in expected_visualizations:

        if not visualizations.get(name):
            raise RuntimeError(f"Grad-CAM visualization missing: " f"{name}")

        print(f"PASS - {name}: " f"{visualizations[name]}")

    print("PASS - All Grad-CAM visualization references validated.")

    # --------------------------------------------------------------
    # 4. Integrate into MedGemma context
    # --------------------------------------------------------------

    print()
    print("[4/4] Integrating Grad-CAM evidence " "into MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    integrated_context = GradCAMMedGemmaIntegration.add_to_medgemma_context(
        analysis_result,
        context,
    )

    integrated_gradcam = integrated_context["gradcam"]

    if integrated_gradcam.get("target_class") != gradcam_evidence["target_class"]:

        raise RuntimeError("Integrated target class does not match.")

    if (
        integrated_gradcam.get("confidence_percent")
        != gradcam_evidence["confidence_percent"]
    ):

        raise RuntimeError("Integrated confidence does not match.")

    if integrated_gradcam.get("slice_index") != gradcam_evidence["slice_index"]:

        raise RuntimeError("Integrated slice index does not match.")

    if integrated_gradcam.get("visualizations") != gradcam_evidence["visualizations"]:

        raise RuntimeError("Integrated visualization references " "do not match.")

    if not integrated_gradcam.get("interpretation"):

        raise RuntimeError("Grad-CAM interpretation policy is missing.")

    print("PASS - Grad-CAM evidence integrated.")

    print("PASS - Grad-CAM confidence integrated.")

    print("PASS - Grad-CAM slice integrated.")

    print("PASS - Grad-CAM visualization references integrated.")

    print("PASS - Grad-CAM clinical interpretation restriction integrated.")

    print()
    print("=" * 70)
    print("6.12 GRAD-CAM INTEGRATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
