"""
6.10 Swin Integration Test
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.swin_medgemma_integration import (
    SwinMedGemmaIntegration,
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
    print("6.10 SWIN INTEGRATION TEST")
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
    # 1. Extract Swin evidence
    # --------------------------------------------------------------

    print()
    print("[1/4] Extracting Swin classification evidence...")

    swin_evidence = SwinMedGemmaIntegration.extract_classification(analysis_result)

    print(f"Predicted tumor type: " f"{swin_evidence['predicted_tumor_type']}")

    print(f"Confidence: " f"{swin_evidence['confidence_percent']}")

    print(f"Model: " f"{swin_evidence['model']}")

    print("PASS - Swin evidence extracted.")

    # --------------------------------------------------------------
    # 2. Validate classification
    # --------------------------------------------------------------

    print()
    print("[2/4] Validating Swin classification...")

    if swin_evidence["predicted_tumor_type"] not in {"GLI", "MEN", "PIT"}:

        raise RuntimeError("Invalid Swin tumor class.")

    confidence = swin_evidence["confidence_percent"]

    if not 0.0 <= confidence <= 100.0:
        raise RuntimeError("Invalid Swin confidence.")

    probabilities = swin_evidence["probabilities"]

    if not probabilities:
        raise RuntimeError("Swin probabilities are missing.")

    print("PASS - Tumor class validated.")
    print("PASS - Confidence validated.")
    print("PASS - Class probabilities validated.")

    # --------------------------------------------------------------
    # 3. Build existing MedGemma context
    # --------------------------------------------------------------

    print()
    print("[3/4] Building MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    print("PASS - Existing MedGemma context created.")

    # --------------------------------------------------------------
    # 4. Integrate Swin evidence
    # --------------------------------------------------------------

    print()
    print("[4/4] Integrating Swin evidence into MedGemma context...")

    integrated_context = SwinMedGemmaIntegration.add_to_medgemma_context(
        analysis_result,
        context,
    )

    integrated_classification = integrated_context["classification"]

    if (
        integrated_classification.get("predicted_tumor_type")
        != swin_evidence["predicted_tumor_type"]
    ):
        raise RuntimeError("Integrated tumor type does not match Swin.")

    if (
        integrated_classification.get("confidence_percent")
        != swin_evidence["confidence_percent"]
    ):
        raise RuntimeError("Integrated confidence does not match Swin.")

    if integrated_classification.get("probabilities") != swin_evidence["probabilities"]:
        raise RuntimeError("Integrated probabilities do not match Swin.")

    if integrated_classification.get("model") != swin_evidence["model"]:
        raise RuntimeError("Integrated model does not match Swin.")

    print("PASS - Swin tumor classification integrated.")

    print("PASS - Swin confidence integrated.")

    print("PASS - Swin probabilities integrated.")

    print("PASS - Swin model information integrated.")

    print()
    print("=" * 70)
    print("6.10 SWIN INTEGRATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
