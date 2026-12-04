"""
MedGemma 1.5 4B - 4-bit Loading Test

Purpose:
    1. Download the official MedGemma 1.5 4B model if not cached.
    2. Load it using 4-bit NF4 quantization.
    3. Verify GPU/CPU memory placement.
    4. Run a minimal text-generation test.

This file is ONLY for testing.
It does not modify the Flask application or project pipeline.
"""

import os
import gc
import torch

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "google/medgemma-1.5-4b-it"


# ============================================================
# ENVIRONMENT CHECK
# ============================================================

print("=" * 70)
print("MEDGEMMA 1.5 4B - 4-BIT LOADING TEST")
print("=" * 70)

print("\n[1] Environment")
print("-" * 70)

print(f"PyTorch       : {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version  : {torch.version.cuda}")

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. "
        "This test requires the CUDA-enabled PyTorch environment."
    )

gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

print(f"GPU           : {gpu_name}")
print(f"VRAM          : {gpu_memory:.2f} GB")


# ============================================================
# CLEAR UNUSED CUDA MEMORY
# ============================================================

gc.collect()
torch.cuda.empty_cache()


# ============================================================
# 4-BIT QUANTIZATION CONFIGURATION
# ============================================================

print("\n[2] Creating 4-bit quantization configuration")
print("-" * 70)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("Quantization : 4-bit")
print("Type         : NF4")
print("Compute dtype: float16")
print("Double quant : True")


# ============================================================
# LOAD PROCESSOR
# ============================================================

print("\n[3] Loading MedGemma processor")
print("-" * 70)

processor = AutoProcessor.from_pretrained(
    MODEL_ID
)

print(f"Processor    : {processor.__class__.__name__}")
print("Processor    : OK")


# ============================================================
# LOAD MODEL
# ============================================================

print("\n[4] Loading MedGemma model")
print("-" * 70)

print(f"Model        : {MODEL_ID}")
print()
print("IMPORTANT:")
print("- The model weights may download several GB.")
print("- This is the complete MedGemma 1.5 4B checkpoint.")
print("- 4-bit quantization is applied while loading.")
print("- Do not close this terminal while loading.")
print()

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

print("\nModel loading completed successfully.")


# ============================================================
# MODEL INFORMATION
# ============================================================

print("\n[5] Model information")
print("-" * 70)

print(f"Model class  : {model.__class__.__name__}")
print(f"Device map   : {getattr(model, 'hf_device_map', 'Not available')}")


# ============================================================
# GPU MEMORY CHECK
# ============================================================

print("\n[6] GPU memory usage")
print("-" * 70)

allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)

print(f"Allocated VRAM: {allocated:.2f} GB")
print(f"Reserved VRAM : {reserved:.2f} GB")
print(f"Total VRAM    : {gpu_memory:.2f} GB")


# ============================================================
# MINIMAL GENERATION TEST
# ============================================================

print("\n[7] Running minimal generation test")
print("-" * 70)

prompt = (
    "What is the purpose of analyzing a brain MRI? "
    "Answer in one short sentence."
)

inputs = processor(
    text=prompt,
    return_tensors="pt",
)

# Move inputs to the same device used by the model's first component.
input_device = next(model.parameters()).device
inputs = {
    key: value.to(input_device)
    if hasattr(value, "to")
    else value
    for key, value in inputs.items()
}

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,
    )

generated_text = processor.decode(
    output_ids[0],
    skip_special_tokens=True,
)

print("\nGenerated output:")
print("-" * 70)
print(generated_text)


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("MEDGEMMA LOADING TEST COMPLETE")
print("=" * 70)

print("Processor       : PASS")
print("4-bit loading   : PASS")
print("Model loading   : PASS")
print("Generation test : PASS")
print("=" * 70)