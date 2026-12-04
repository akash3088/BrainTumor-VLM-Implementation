"""
MedGemma 1.5 4B
Generation Configuration Diagnostic

This diagnostic checks the model's generation configuration
before modifying the multimodal inference implementation.
"""

from PIL import Image, ImageDraw

import torch

from backend.services.medgemma_service import MedGemmaService


def create_test_image():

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
    print("MEDGEMMA GENERATION CONFIGURATION DIAGNOSTIC")
    print("=" * 70)

    # ========================================================
    # LOAD SERVICE
    # ========================================================

    service = MedGemmaService()

    print("\nLoading MedGemma...")

    service.load_model()

    print("\nPASS - Model loaded.")

    # ========================================================
    # GENERATION CONFIG
    # ========================================================

    print("\n" + "=" * 70)
    print("MODEL GENERATION CONFIGURATION")
    print("=" * 70)

    config = service.model.generation_config

    print(f"bos_token_id:        {config.bos_token_id}")

    print(f"eos_token_id:        {config.eos_token_id}")

    print(f"pad_token_id:        {config.pad_token_id}")

    print(
        f"decoder_start_token_id: " f"{getattr(config, 'decoder_start_token_id', None)}"
    )

    print(f"do_sample:           {config.do_sample}")

    print(f"max_length:          {config.max_length}")

    # ========================================================
    # TOKENIZER SPECIAL TOKENS
    # ========================================================

    print("\n" + "=" * 70)
    print("PROCESSOR / TOKENIZER SPECIAL TOKENS")
    print("=" * 70)

    tokenizer = service.processor.tokenizer

    print(f"Tokenizer class: " f"{tokenizer.__class__.__name__}")

    print(f"Tokenizer EOS ID: " f"{tokenizer.eos_token_id}")

    print(f"Tokenizer BOS ID: " f"{tokenizer.bos_token_id}")

    print(f"Tokenizer PAD ID: " f"{tokenizer.pad_token_id}")

    print(f"Tokenizer EOS token: " f"{repr(tokenizer.eos_token)}")

    print(f"Tokenizer PAD token: " f"{repr(tokenizer.pad_token)}")

    # ========================================================
    # TEST INPUT
    # ========================================================

    print("\n" + "=" * 70)
    print("PREPARING MULTIMODAL INPUT")
    print("=" * 70)

    image = create_test_image()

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
                    "text": (
                        "Describe the visible shapes in this image "
                        "in one short sentence."
                    ),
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

    print(f"Input IDs shape: " f"{tuple(inputs['input_ids'].shape)}")

    print(f"Input IDs dtype: " f"{inputs['input_ids'].dtype}")

    # ========================================================
    # RAW GENERATION
    # ========================================================

    print("\n" + "=" * 70)
    print("TESTING RAW GENERATION")
    print("=" * 70)

    with torch.inference_mode():

        output_ids = service.model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )

    print(f"Output shape: " f"{tuple(output_ids.shape)}")

    # ========================================================
    # TOKEN INSPECTION
    # ========================================================

    input_length = inputs["input_ids"].shape[-1]

    generated_ids = output_ids[0, input_length:]

    print(f"Generated token count: " f"{generated_ids.shape[-1]}")

    print("\nGenerated token IDs:")

    print(generated_ids.tolist())

    # ========================================================
    # DECODE WITHOUT SKIPPING SPECIAL TOKENS
    # ========================================================

    raw_generated_text = service.processor.decode(
        generated_ids,
        skip_special_tokens=False,
    )

    print("\nRaw generated tokens:")

    print("-" * 70)

    print(repr(raw_generated_text))

    print("-" * 70)

    # ========================================================
    # DECODE WITH SPECIAL TOKENS REMOVED
    # ========================================================

    clean_generated_text = service.processor.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    print("\nClean generated text:")

    print("-" * 70)

    print(repr(clean_generated_text))

    print("-" * 70)

    # ========================================================
    # UNIQUE TOKEN IDs
    # ========================================================

    unique_ids = sorted(set(generated_ids.tolist()))

    print("\nUnique generated token IDs:")

    print(unique_ids)

    # ========================================================
    # CLEANUP
    # ========================================================

    print("\nReleasing resources...")

    service.unload()

    print("\n" + "=" * 70)
    print("GENERATION CONFIGURATION DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
