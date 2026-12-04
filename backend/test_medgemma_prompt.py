"""
Test MedGemma Prompt Builder

Pipeline:
    result.json
        ↓
    build_medgemma_context()
        ↓
    build_medgemma_prompt()
        ↓
    Final MedGemma prompt

This test DOES NOT load MedGemma and DOES NOT download anything.
"""

import json
import sys
from pathlib import Path

from backend.services.medgemma_context import build_medgemma_context
from backend.services.medgemma_prompt import build_medgemma_prompt

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# FIND LATEST RESULT
# ============================================================

OUTPUT_ROOT = PROJECT_ROOT / "backend" / "uploads"

result_files = [
    path
    for path in OUTPUT_ROOT.rglob("*.json")
    if path.name.lower()
    in {
        "result.json",
        "results.json",
        "analysis.json",
    }
]

if not result_files:
    raise FileNotFoundError("No analysis result JSON was found.")


result_file = max(result_files, key=lambda path: path.stat().st_mtime)


# ============================================================
# LOAD RESULT
# ============================================================

print("=" * 70)
print("MEDGEMMA PROMPT BUILDER TEST")
print("=" * 70)

print(f"\nResult file:")
print(result_file)

with open(result_file, "r", encoding="utf-8") as file:
    analysis_result = json.load(file)

print("\nOriginal analysis result: OK")


# ============================================================
# BUILD STRUCTURED CONTEXT
# ============================================================

context = build_medgemma_context(analysis_result)

print("Structured AI context: OK")


# ============================================================
# BUILD MEDGEMMA PROMPT
# ============================================================

prompt = build_medgemma_prompt(context)

print("MedGemma prompt: OK")


# ============================================================
# DISPLAY PROMPT
# ============================================================

print("\n" + "=" * 70)
print("FINAL MEDGEMMA PROMPT")
print("=" * 70)

print(prompt)


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("PROMPT VALIDATION")
print("=" * 70)

checks = {
    "Brain MRI analysis": "Brain MRI" in prompt,
    "Predicted tumor type": (
        "predicted_tumor_type" in prompt
        and str(context["classification"]["predicted_tumor_type"]) in prompt
    ),
    "Classification confidence": ("confidence_percent" in prompt),
    "Segmentation evidence": ("predicted_tumor_slices" in prompt),
    "Tumor measurements": ("tumor_area_mm2" in prompt),
    "Approximate location": ("approximate_location" in prompt),
    "Grad-CAM evidence": ("target_class" in prompt),
    "Clinical findings instruction": ("FINDINGS" in prompt),
    "AI-assisted impression instruction": ("AI-ASSISTED IMPRESSION" in prompt),
    "Limitations instruction": ("LIMITATIONS" in prompt),
    "No fabrication instruction": ("Do not fabricate" in prompt),
}


failed = False

for name, passed in checks.items():

    if passed:
        print(f"✅ {name}")

    else:
        print(f"❌ {name}")
        failed = True


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)

if failed:
    print("❌ MEDGEMMA PROMPT TEST FAILED")
    print("=" * 70)
    raise SystemExit(1)

print("✅ MEDGEMMA PROMPT TEST PASSED")
print("=" * 70)

print("\n6B structured evidence pipeline is ready.")
