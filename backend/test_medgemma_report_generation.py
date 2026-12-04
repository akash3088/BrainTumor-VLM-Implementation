"""
6.16 Report Generation Test

Tests the complete report-generation path:

result.json
    ->
MedGemma context
    ->
Clinical prompt
    ->
MRI image
    ->
MedGemma 1.5 4B
    ->
Generated Brain MRI report
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.medgemma_prompt import (
    MedGemmaClinicalPromptBuilder,
)

from backend.services.medgemma_service import (
    MedGemmaService,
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


def find_mri_image(
    result_path: Path,
    analysis_result: dict,
) -> Path:

    visualization = analysis_result.get("segmentation", {}).get("visualization", {})

    mri_reference = visualization.get("mri_image")

    if not mri_reference:
        raise RuntimeError("MRI visualization reference missing.")

    study_output_dir = result_path.parent

    image_path = study_output_dir / mri_reference

    if not image_path.exists():

        raise RuntimeError(f"MRI image not found: " f"{image_path}")

    return image_path


def main():

    print("=" * 70)
    print("6.16 REPORT GENERATION TEST")
    print("=" * 70)

    # --------------------------------------------------------------
    # 1. Load analysis result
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

    print("PASS - Analysis result loaded.")

    # --------------------------------------------------------------
    # 2. Build context
    # --------------------------------------------------------------

    print()
    print("[1/5] Building MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    print("PASS - MedGemma context built.")

    # --------------------------------------------------------------
    # 3. Build clinical prompt
    # --------------------------------------------------------------

    print()
    print("[2/5] Building clinical prompt...")

    prompt = MedGemmaClinicalPromptBuilder.build(context)

    if not prompt.strip():
        raise RuntimeError("Clinical prompt is empty.")

    print(f"PASS - Clinical prompt built " f"({len(prompt)} characters).")

    # --------------------------------------------------------------
    # 4. Load MRI image
    # --------------------------------------------------------------

    print()
    print("[3/5] Loading MRI image...")

    image_path = find_mri_image(
        result_path,
        analysis_result,
    )

    image = Image.open(image_path).convert("RGB")

    print(f"PASS - MRI image loaded: " f"{image_path}")

    print(f"PASS - MRI image size: " f"{image.size}")

    # --------------------------------------------------------------
    # 5. Generate report
    # --------------------------------------------------------------

    print()
    print("[4/5] Loading MedGemma and generating report...")

    service = MedGemmaService()

    result = service.generate_brain_mri_report(
        image=image,
        clinical_prompt=prompt,
        max_new_tokens=512,
    )

    if not result.get("success"):
        raise RuntimeError("MedGemma report generation failed.")

    report = result.get(
        "report",
        "",
    )

    if (
        not isinstance(
            report,
            str,
        )
        or not report.strip()
    ):

        raise RuntimeError("Generated report is empty.")

    print("PASS - MedGemma generated report.")

    print()
    print("[5/5] Generated Brain MRI report:")

    print()
    print("-" * 70)

    print(report)

    print("-" * 70)

    print()
    print(f"Model: {result['model']}")

    print("PASS - Non-empty report returned.")

    # --------------------------------------------------------------
    # Final
    # --------------------------------------------------------------

    print()
    print("=" * 70)
    print("6.16 REPORT GENERATION TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
