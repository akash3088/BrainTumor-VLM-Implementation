"""
Test MedGemma Context Builder

Loads an existing analysis result from the implementation project's
study output and verifies that it can be converted into the structured
context expected by MedGemma.
"""

import json
import sys
from pathlib import Path

from backend.services.medgemma_context import build_medgemma_context


# ============================================================
# FIND PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# FIND ANALYSIS RESULT FILES
# ============================================================

OUTPUT_ROOT = PROJECT_ROOT / "backend" / "uploads"

print("=" * 70)
print("MEDGEMMA STRUCTURED CONTEXT TEST")
print("=" * 70)

print(f"\nProject root : {PROJECT_ROOT}")
print(f"Search root  : {OUTPUT_ROOT}")


# ============================================================
# SEARCH FOR RESULT JSON
# ============================================================

result_files = list(OUTPUT_ROOT.rglob("*.json"))

# Ignore unrelated JSON files if any
result_files = [
    path for path in result_files
    if path.name.lower() in {
        "result.json",
        "results.json",
        "analysis.json",
    }
]


# ============================================================
# CHECK RESULT FILE
# ============================================================

if not result_files:
    print("\n❌ No analysis result JSON file found.")
    print("\nAvailable JSON files:")
    
    all_json = list(OUTPUT_ROOT.rglob("*.json"))

    if all_json:
        for path in all_json[:20]:
            print(f"  - {path}")
    else:
        print("  None found.")

    print(
        "\nIf your result JSON is stored somewhere else, "
        "we will adjust the test to your actual output structure."
    )

    raise SystemExit(1)


# Use the most recently modified result
result_file = max(
    result_files,
    key=lambda path: path.stat().st_mtime
)


print(f"\nUsing result file:")
print(f"  {result_file}")


# ============================================================
# LOAD JSON
# ============================================================

with open(
    result_file,
    "r",
    encoding="utf-8"
) as file:
    analysis_result = json.load(file)


print("\nOriginal result loaded: OK")


# ============================================================
# BUILD MEDGEMMA CONTEXT
# ============================================================

context = build_medgemma_context(
    analysis_result
)


print("\nStructured MedGemma context created: OK")


# ============================================================
# DISPLAY STRUCTURE
# ============================================================

print("\n" + "=" * 70)
print("STRUCTURED AI EVIDENCE")
print("=" * 70)

print(
    json.dumps(
        context,
        indent=2,
        ensure_ascii=False
    )
)


# ============================================================
# BASIC VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

required_sections = [
    "task",
    "classification",
    "segmentation",
    "tumor_analysis",
    "gradcam",
    "visualizations",
    "clinical_generation_note",
]

failed = False

for section in required_sections:
    if section in context:
        print(f"✅ {section}")
    else:
        print(f"❌ {section}")
        failed = True


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)

if failed:
    print("❌ STRUCTURED CONTEXT TEST FAILED")
    print("=" * 70)
    raise SystemExit(1)

print("✅ STRUCTURED CONTEXT TEST PASSED")
print("=" * 70)