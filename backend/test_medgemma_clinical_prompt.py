"""
6.15 Clinical Prompt Test
"""

import json
from pathlib import Path

from backend.services.medgemma_context import (
    MedGemmaContextBuilder,
)

from backend.services.medgemma_prompt import (
    MedGemmaClinicalPromptBuilder,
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
    print("6.15 CLINICAL PROMPT TEST")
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

    print("PASS - Existing analysis result loaded.")

    # --------------------------------------------------------------
    # 2. Build validated context
    # --------------------------------------------------------------

    print()
    print("[1/5] Building validated MedGemma context...")

    context = MedGemmaContextBuilder.build(analysis_result)

    print("PASS - Context created.")

    # --------------------------------------------------------------
    # 3. Build clinical prompt
    # --------------------------------------------------------------

    print()
    print("[2/5] Building clinical prompt...")

    prompt = MedGemmaClinicalPromptBuilder.build(context)

    if not isinstance(
        prompt,
        str,
    ):
        raise RuntimeError("Clinical prompt is not a string.")

    if len(prompt.strip()) == 0:
        raise RuntimeError("Clinical prompt is empty.")

    print(f"PASS - Clinical prompt created " f"({len(prompt)} characters).")

    # --------------------------------------------------------------
    # 4. Validate required instructions
    # --------------------------------------------------------------

    print()
    print("[3/5] Validating clinical safety instructions...")

    required_instructions = [
        "Use ONLY the supplied validated AI evidence",
        "Do not invent",
        "AI-generated prediction",
        "AI-derived measurements",
        "Grad-CAM",
        "not an independently verified",
        "histopathological confirmation",
        "Do not provide treatment recommendations",
    ]

    prompt_lower = prompt.lower()

    for instruction in required_instructions:

        if instruction.lower() not in prompt_lower:
            raise RuntimeError("Required instruction missing: " f"{instruction}")

        print(f"PASS - {instruction}")

    # --------------------------------------------------------------
    # 5. Validate report structure and evidence
    # --------------------------------------------------------------

    print()
    print("[4/5] Validating report structure instructions...")

    required_sections = [
        "1. FINDINGS",
        "2. AI-ASSISTED IMPRESSION",
        "3. QUANTITATIVE ANALYSIS",
        "4. EXPLAINABILITY",
        "5. LIMITATIONS",
    ]

    for section in required_sections:

        if section.lower() not in prompt_lower:
            raise RuntimeError(f"Required report section missing: " f"{section}")

        print(f"PASS - {section}")

    # --------------------------------------------------------------
    # Validate actual evidence appears in prompt
    # --------------------------------------------------------------

    print()
    print("[5/5] Validating supplied AI evidence...")

    classification = context["classification"]

    tumor_type = str(classification["predicted_tumor_type"])

    confidence = str(classification["confidence_percent"])

    gradcam = context["gradcam"]

    target_class = str(gradcam["target_class"])

    if tumor_type not in prompt:
        raise RuntimeError("Predicted tumor type not included.")

    print(f"PASS - Tumor type included: " f"{tumor_type}")

    if confidence not in prompt:
        raise RuntimeError("Classification confidence not included.")

    print(f"PASS - Classification confidence included: " f"{confidence}")

    if target_class not in prompt:
        raise RuntimeError("Grad-CAM target class not included.")

    print(f"PASS - Grad-CAM target class included: " f"{target_class}")

    print()
    print("=" * 70)
    print("6.15 CLINICAL PROMPT TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
