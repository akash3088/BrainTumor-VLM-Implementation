"""
MedGemma 1.5 4B
6.7 Basic VLM Test - Diagnostic Version

Tests image + text inference and prints generation details
to diagnose empty decoded output.
"""

from PIL import Image, ImageDraw

from backend.services.medgemma_service import MedGemmaService


def create_test_image():
    """
    Create a simple synthetic image.
    """

    image = Image.new(
        "RGB",
        (256, 256),
        "white",
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (50, 50, 200, 200),
        outline="black",
        width=4,
    )

    draw.ellipse(
        (90, 90, 160, 160),
        outline="black",
        width=4,
    )

    return image


def main():

    print("=" * 70)
    print("6.7 BASIC MEDGEMMA VLM DIAGNOSTIC TEST")
    print("=" * 70)

    # ========================================================
    # STEP 1 — IMAGE
    # ========================================================

    print("\n[1/5] Creating synthetic test image...")

    image = create_test_image()

    print(f"PASS - Image created: {image.size}")

    # ========================================================
    # STEP 2 — SERVICE
    # ========================================================

    print("\n[2/5] Creating MedGemma service...")

    service = MedGemmaService()

    print("PASS - Service created.")

    # ========================================================
    # STEP 3 — LOAD MODEL
    # ========================================================

    print("\n[3/5] Loading MedGemma...")

    service.load_model()

    if not service.loaded:
        raise RuntimeError("MedGemma failed to load.")

    print("PASS - MedGemma loaded.")

    # ========================================================
    # STEP 4 — PREPARE MULTIMODAL INPUT
    # ========================================================

    print("\n[4/5] Preparing image + text input...")

    prompt = (
        "Describe the visible shapes in this image in one "
        "short sentence. Do not provide medical information."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    inputs = service.processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    model_device = next(service.model.parameters()).device

    inputs = {
        key: value.to(model_device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

    print("PASS - Multimodal inputs prepared.")

    print(f"Input keys: {list(inputs.keys())}")

    if "input_ids" in inputs:
        print(f"Input token shape: " f"{tuple(inputs['input_ids'].shape)}")

    # ========================================================
    # GENERATE DIRECTLY
    # ========================================================

    print("\nRunning raw MedGemma generation...")

    import torch

    with torch.inference_mode():

        output_ids = service.model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )

    print(f"Output token shape: " f"{tuple(output_ids.shape)}")

    input_length = inputs["input_ids"].shape[-1]

    output_length = output_ids.shape[-1]

    generated_length = output_length - input_length

    print(f"Input token count:     {input_length}")

    print(f"Output token count:    {output_length}")

    print(f"Generated token count: {generated_length}")

    # ========================================================
    # DECODE FULL OUTPUT
    # ========================================================

    print("\nDecoding full output sequence...")

    full_text = service.processor.decode(
        output_ids[0],
        skip_special_tokens=False,
    )

    print("-" * 70)
    print(full_text)
    print("-" * 70)

    # ========================================================
    # DECODE GENERATED PART
    # ========================================================

    print("\nDecoding generated portion...")

    generated_ids = output_ids[0, input_length:]

    generated_text = service.processor.decode(
        generated_ids,
        skip_special_tokens=False,
    ).strip()

    print("-" * 70)
    print(generated_text)
    print("-" * 70)

    # ========================================================
    # CLEANUP
    # ========================================================

    print("\n[5/5] Releasing resources...")

    service.unload()

    print("PASS - Resources released.")

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 70)

    if generated_text:

        print("6.7 DIAGNOSTIC GENERATION PRODUCED OUTPUT")
        print("=" * 70)

        print("\nGenerated text is available.")

    else:

        print("6.7 DIAGNOSTIC: EMPTY GENERATED OUTPUT")
        print("=" * 70)

        print(
            "\nThe diagnostic information above is required "
            "before changing the service implementation."
        )


if __name__ == "__main__":
    main()
