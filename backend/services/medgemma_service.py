"""
MedGemma 1.5 4B Service

Production service for multimodal Brain MRI analysis.

Configuration:
- 4-bit NF4 quantization
- BF16 compute
- Local Hugging Face cache
- AutoProcessor
- AutoModelForImageTextToText

This service does NOT:
- perform tumor segmentation
- perform tumor classification
- generate Grad-CAM
- create the evidence context
- validate evidence

It only performs MedGemma inference and returns the final
assistant response for downstream report parsing.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


class MedGemmaService:

    MODEL_ID = "google/medgemma-1.5-4b-it"

    # ==============================================================
    # MEDGEMMA SPECIAL TOKEN CONTROL
    # ==============================================================

    # Your tokenizer was verified to contain:
    #
    # <unused94> -> 100
    # <unused95> -> 101
    #
    # MedGemma was repeatedly starting its generated response with:
    #
    # <unused94>thought
    #
    # Token 100 is therefore blocked during report generation.

    THOUGHT_TOKEN_ID = 100

    # ==============================================================
    # REPORT CONFIGURATION
    # ==============================================================

    DEFAULT_MAX_NEW_TOKENS = 8192

    REPORT_HEADINGS = (
        "FINDINGS",
        "AI-ASSISTED IMPRESSION",
        "QUANTITATIVE ANALYSIS",
        "EXPLAINABILITY",
        "LIMITATIONS",
    )

    def __init__(
        self,
        model_id: Optional[str] = None,
    ):

        self.model_id = model_id or self.MODEL_ID

        self.processor = None
        self.model = None

    # ==============================================================
    # MODEL LOADING
    # ==============================================================

    def load(self) -> None:
        """
        Load MedGemma using the already-downloaded local cache.

        Configuration:
        - 4-bit NF4
        - BF16 compute
        - device_map="auto"
        """

        if self.model is not None:
            return

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for MedGemma."
            )

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "This GPU does not support BF16."
            )

        print("Loading MedGemma 1.5 4B...")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        # ----------------------------------------------------------
        # Load ONLY from local Hugging Face cache.
        #
        # This prevents unnecessary DNS/network requests to:
        #
        # https://huggingface.co
        # ----------------------------------------------------------

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            local_files_only=True,
            trust_remote_code=True,
        )

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            local_files_only=True,
            quantization_config=quantization_config,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        # ----------------------------------------------------------
        # Explicit tokenizer generation configuration
        # ----------------------------------------------------------

        tokenizer = self.processor.tokenizer

        if tokenizer.pad_token_id is not None:
            self.model.generation_config.pad_token_id = (
                tokenizer.pad_token_id
            )

        if tokenizer.eos_token_id is not None:
            self.model.generation_config.eos_token_id = (
                tokenizer.eos_token_id
            )

        if tokenizer.bos_token_id is not None:
            self.model.generation_config.bos_token_id = (
                tokenizer.bos_token_id
            )

        print("MedGemma loaded successfully.")
        print(f"Model: {self.model_id}")
        print("Quantization: 4-bit NF4")
        print("Compute dtype: BF16")
        print(
            f"Thought token blocked: "
            f"<unused94> = {self.THOUGHT_TOKEN_ID}"
        )

    # ==============================================================
    # UNLOAD
    # ==============================================================

    def unload(self) -> None:
        """
        Release model and GPU memory.
        """

        self.model = None
        self.processor = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ==============================================================
    # STATUS
    # ==============================================================

    def is_loaded(self) -> bool:
        return (
            self.model is not None
            and self.processor is not None
        )

    # ==============================================================
    # GENERATION KWARGS
    # ==============================================================

    def _get_generation_kwargs(
        self,
        max_new_tokens: int,
    ) -> Dict[str, Any]:
        """
        Build deterministic generation configuration.

        The critical part is bad_words_ids=[[100]], which prevents
        MedGemma from generating <unused94>, the token that has
        repeatedly started the exposed thought sequence.
        """

        return {
            "max_new_tokens": max_new_tokens,

            # ------------------------------------------------------
            # Deterministic generation.
            # ------------------------------------------------------

            "do_sample": False,

            # ------------------------------------------------------
            # Prevent MedGemma from entering:
            #
            # <unused94>thought
            #
            # Token 100 was verified from the actual tokenizer.
            # ------------------------------------------------------

            "bad_words_ids": [
                [self.THOUGHT_TOKEN_ID]
            ],
        }

    # ==============================================================
    # TEXT GENERATION
    # ==============================================================

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
    ) -> str:

        if not isinstance(
            prompt,
            str,
        ):
            raise ValueError(
                "prompt must be a string."
            )

        if not prompt.strip():
            raise ValueError(
                "prompt cannot be empty."
            )

        self.load()

        inputs = self.processor(
            text=prompt,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.model.device)
            for key, value in inputs.items()
        }

        generation_kwargs = self._get_generation_kwargs(
            max_new_tokens
        )

        with torch.inference_mode():

            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        input_length = inputs[
            "input_ids"
        ].shape[-1]

        generated_ids = output_ids[
            :,
            input_length:
        ]

        text = self.processor.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        return text.strip()

    # ==============================================================
    # MULTIMODAL GENERATION
    # ==============================================================

    def generate_multimodal(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
    ) -> str:

        if not isinstance(
            image,
            Image.Image,
        ):
            raise ValueError(
                "image must be a PIL Image."
            )

        if not isinstance(
            prompt,
            str,
        ):
            raise ValueError(
                "prompt must be a string."
            )

        if not prompt.strip():
            raise ValueError(
                "prompt cannot be empty."
            )

        self.load()

        image = image.convert("RGB")

        # ----------------------------------------------------------
        # Multimodal conversation
        # ----------------------------------------------------------

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ]

        # ----------------------------------------------------------
        # Use the verified local MedGemma chat template.
        #
        # It ends with:
        #
        # <start_of_turn>model
        #
        # No explicit <unused94>thought is inserted here.
        # ----------------------------------------------------------

        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
        )

        inputs = {
            key: (
                value.to(self.model.device)
                if hasattr(
                    value,
                    "to",
                )
                else value
            )
            for key, value in inputs.items()
        }

        generation_kwargs = self._get_generation_kwargs(
            max_new_tokens
        )

        print()
        print("=" * 70)
        print("MEDGEMMA GENERATION CONFIGURATION")
        print("=" * 70)
        print(
            f"Max new tokens : {max_new_tokens}"
        )
        print(
            "Sampling       : False"
        )
        print(
            f"Blocked token  : "
            f"<unused94> ({self.THOUGHT_TOKEN_ID})"
        )
        print("=" * 70)

        with torch.inference_mode():

            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        input_length = inputs[
            "input_ids"
        ].shape[-1]

        generated_ids = output_ids[
            :,
            input_length:
        ]

        generated_text = self.processor.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        # ----------------------------------------------------------
        # RAW OUTPUT
        # ----------------------------------------------------------

        print()
        print("=" * 70)
        print("MEDGEMMA RAW GENERATED OUTPUT")
        print("=" * 70)
        print(generated_text)
        print("=" * 70)

        # ----------------------------------------------------------
        # Safety check.
        #
        # If the tokenizer/model somehow still exposes the literal
        # thought marker, do NOT send it downstream.
        # ----------------------------------------------------------

        if "<unused94>" in generated_text.lower():

            raise RuntimeError(
                "MedGemma still generated <unused94> despite "
                "blocking token ID 100."
            )

        # ----------------------------------------------------------
        # Check whether the model actually generated report
        # headings.
        # ----------------------------------------------------------

        upper_text = generated_text.upper()

        found_headings = [
            heading
            for heading in self.REPORT_HEADINGS
            if heading in upper_text
        ]

        print()
        print("=" * 70)
        print("MEDGEMMA REPORT HEADING CHECK")
        print("=" * 70)
        print(
            f"Found sections: "
            f"{len(found_headings)}/"
            f"{len(self.REPORT_HEADINGS)}"
        )

        for heading in self.REPORT_HEADINGS:

            if heading in found_headings:
                print(f"[OK] {heading}")
            else:
                print(f"[MISSING] {heading}")

        print("=" * 70)

        # ----------------------------------------------------------
        # We deliberately do NOT run the old "findings extraction"
        # here.
        #
        # The backend integration already owns report parsing and
        # validation.
        #
        # This service's job is simply to prevent thought mode and
        # return the generated assistant answer.
        # ----------------------------------------------------------

        final_text = generated_text.strip()

        if not final_text:
            raise RuntimeError(
                "MedGemma returned an empty response."
            )

        print()
        print("=" * 70)
        print("MEDGEMMA FINAL GENERATED RESPONSE")
        print("=" * 70)
        print(final_text)
        print("=" * 70)

        return final_text

    # ==============================================================
    # REPORT GENERATION
    # ==============================================================

    def generate_brain_mri_report(
        self,
        image: Image.Image,
        clinical_prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Dict[str, Any]:
        """
        Generate an AI-assisted Brain MRI report.

        Returns the generated assistant response together with
        generation metadata.
        """

        if not isinstance(
            image,
            Image.Image,
        ):
            raise ValueError(
                "MRI image must be a PIL Image."
            )

        if not isinstance(
            clinical_prompt,
            str,
        ):
            raise ValueError(
                "clinical_prompt must be a string."
            )

        report_text = self.generate_multimodal(
            image=image,
            prompt=clinical_prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

        if not report_text:
            raise RuntimeError(
                "MedGemma returned an empty report."
            )

        return {
            "success": True,
            "model": self.model_id,
            "report": report_text,
            "generation": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "do_sample": False,
                "blocked_token_id": self.THOUGHT_TOKEN_ID,
                "blocked_token": "<unused94>",
            },
        }