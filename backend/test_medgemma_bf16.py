"""
MedGemma 1.5 4B
BF16 Multimodal Generation Test

Tests whether BF16 compute resolves the PAD-token generation
observed with the current FP16 4-bit configuration.
"""

from PIL import Image, ImageDraw

import torch

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
)


MODEL_ID = "google/medgemma-1.5-4b-it"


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
    print("MEDGEMMA BF16 MULTIMODAL TEST")
    print("=" * 70)

    # ========================================================
    # CUDA CHECK
    # ========================================================

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    print(
        f"\nGPU: {torch.cuda.get_device_name(0)}"
    )

    # ========================================================
    # BF16 CHECK
    # ========================================================

    print("\nChecking BF16 support...")

    bf16_supported = torch.cuda.is_bf16_supported()

    print(
        f"BF16 supported: {bf16_supported}"
    )

    if not bf16_supported:
        raise RuntimeError(
            "This GPU does not report BF16 support."
        )

    # ========================================================
    # QUANTIZATION CONFIG
    # ========================================================

    print("\nCreating 4-bit BF16 configuration...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("PASS - 4-bit NF4 + BF16 compute configured.")

    # ========================================================
    # PROCESSOR
    # ========================================================

    print("\nLoading processor...")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
    )

    print(
        f"Processor: "
        f"{processor.__class__.__name__}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    print("\nLoading MedGemma with BF16...")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )

    model.eval()

    print("PASS - MedGemma loaded.")

    # ========================================================
    # GENERATION CONFIG
    # ========================================================

    tokenizer = processor.tokenizer

    print("\nGeneration configuration:")

    print(
        f"PAD: {tokenizer.pad_token_id}"
    )

    print(
        f"EOS: {tokenizer.eos_token_id}"
    )

    print(
        f"BOS: {tokenizer.bos_token_id}"
    )

    # ========================================================
    # IMAGE
    # ========================================================

    print("\nCreating test image...")

    image = create_test_image()

    # ========================================================
    # MULTIMODAL MESSAGE
    # ========================================================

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
                        "Describe the visible shapes in this "
                        "image in one short sentence."
                    ),
                },
            ],
        }
    ]

    # ========================================================
    # PROCESS INPUT
    # ========================================================

    print("\nPreparing multimodal input...")

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    model_device = next(
        model.parameters()
    ).device

    inputs = {
        key: value.to(model_device)
        if hasattr(value, "to")
        else value
        for key, value in inputs.items()
    }

    print(
        f"Input shape: "
        f"{tuple(inputs['input_ids'].shape)}"
    )

    # ========================================================
    # GENERATION
    # ========================================================

    print("\nGenerating response with BF16...")

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # ========================================================
    # TOKEN ANALYSIS
    # ========================================================

    input_length = inputs["input_ids"].shape[-1]

    generated_ids = output_ids[
        0,
        input_length:
    ]

    print(
        f"\nInput tokens: "
        f"{input_length}"
    )

    print(
        f"Output tokens: "
        f"{output_ids.shape[-1]}"
    )

    print(
        f"Generated tokens: "
        f"{generated_ids.shape[-1]}"
    )

    print(
        "\nGenerated token IDs:"
    )

    print(
        generated_ids.tolist()
    )

    # ========================================================
    # DECODE
    # ========================================================

    generated_text = processor.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    print("\nGenerated response:")

    print("-" * 70)
    print(generated_text)
    print("-" * 70)

    # ========================================================
    # VRAM
    # ========================================================

    allocated = (
        torch.cuda.memory_allocated(0)
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.memory_reserved(0)
        / (1024 ** 3)
    )

    print(
        f"\nAllocated VRAM: {allocated:.2f} GB"
    )

    print(
        f"Reserved VRAM: {reserved:.2f} GB"
    )

    # ========================================================
    # CLEANUP
    # ========================================================

    del model
    del processor

    torch.cuda.empty_cache()

    print("\nResources released.")

    # ========================================================
    # RESULT
    # ========================================================

    print("\n" + "=" * 70)

    if generated_text:

        print("BF16 MULTIMODAL GENERATION PASSED")
        print("=" * 70)
        print(
            "\nMedGemma produced meaningful generated text."
        )

    else:

        print("BF16 MULTIMODAL GENERATION STILL EMPTY")
        print("=" * 70)
        print(
            "\nGeneration still requires further diagnosis."
        )


if __name__ == "__main__":
    main()