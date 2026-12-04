"""
MedGemma Service Test

Tests:
1. MedGemmaService import
2. Model loading
3. Processor loading
4. Service state
5. Basic text generation
6. Resource unloading
"""

from backend.services.medgemma_service import MedGemmaService


def main():

    print("=" * 70)
    print("MEDGEMMA SERVICE TEST")
    print("=" * 70)

    service = MedGemmaService()

    # ========================================================
    # TEST 1 — SERVICE CREATION
    # ========================================================

    print("\n[1/5] Creating MedGemmaService...")

    if service.loaded:
        raise RuntimeError(
            "Service should not be loaded immediately after creation."
        )

    print("PASS - Service created successfully.")

    # ========================================================
    # TEST 2 — MODEL LOADING
    # ========================================================

    print("\n[2/5] Loading MedGemma...")

    service.load_model()

    if not service.loaded:
        raise RuntimeError(
            "MedGemma service did not enter loaded state."
        )

    if service.model is None:
        raise RuntimeError(
            "MedGemma model was not loaded."
        )

    if service.processor is None:
        raise RuntimeError(
            "MedGemma processor was not loaded."
        )

    print("PASS - Model loaded.")
    print("PASS - Processor loaded.")
    print("PASS - Service state = loaded.")

    # ========================================================
    # TEST 3 — BASIC TEXT GENERATION
    # ========================================================

    print("\n[3/5] Testing basic text generation...")

    prompt = (
        "Answer briefly: What is magnetic resonance imaging (MRI)?"
    )

    response = service.generate(
        prompt=prompt,
        max_new_tokens=64,
    )

    if not isinstance(response, str):
        raise RuntimeError(
            "Generation output is not a string."
        )

    response = response.strip()

    if not response:
        raise RuntimeError(
            "MedGemma returned an empty response."
        )

    print("PASS - Text generation completed.")
    print("\nMedGemma response:")
    print("-" * 70)
    print(response)
    print("-" * 70)

    # ========================================================
    # TEST 4 — SECOND GENERATION
    # ========================================================

    print("\n[4/5] Testing repeated generation...")

    second_prompt = (
        "Answer briefly: Name one common use of brain MRI."
    )

    second_response = service.generate(
        prompt=second_prompt,
        max_new_tokens=64,
    )

    if not isinstance(second_response, str):
        raise RuntimeError(
            "Repeated generation output is not a string."
        )

    second_response = second_response.strip()

    if not second_response:
        raise RuntimeError(
            "Repeated generation returned an empty response."
        )

    print("PASS - Repeated generation completed.")

    print("\nSecond response:")
    print("-" * 70)
    print(second_response)
    print("-" * 70)

    # ========================================================
    # TEST 5 — UNLOAD
    # ========================================================

    print("\n[5/5] Testing resource unloading...")

    service.unload()

    if service.loaded:
        raise RuntimeError(
            "Service still reports loaded after unload."
        )

    if service.model is not None:
        raise RuntimeError(
            "Model reference was not released."
        )

    if service.processor is not None:
        raise RuntimeError(
            "Processor reference was not released."
        )

    print("PASS - MedGemma resources released.")

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print("\n" + "=" * 70)
    print("6.6 VLM SERVICE TEST PASSED")
    print("=" * 70)

    print("\n6.6 CHECKLIST")
    print("✓ MedGemmaService created")
    print("✓ MedGemma processor loaded")
    print("✓ MedGemma model loaded")
    print("✓ Service entered loaded state")
    print("✓ Text generation works")
    print("✓ Repeated generation works")
    print("✓ Resource unloading works")
    print("\n6.6 is ready to be marked COMPLETE.")
    print("=" * 70)


if __name__ == "__main__":
    main()