"""
MRI VLM Input Preparation

Prepares MRI images from both supported study types:

1. BraTS
   - T1n
   - T1c
   - T2w
   - T2f

2. PIT
   - T1w

This service does NOT perform:
- tumor classification
- tumor segmentation
- Grad-CAM
- clinical report generation

It only prepares an already-selected MRI slice/image
for MedGemma.
"""

from pathlib import Path

import numpy as np
from PIL import Image


class MRIVLMInputService:
    """
    Prepare MRI slices/images for MedGemma.
    """

    SUPPORTED_STUDY_TYPES = {
        "BRATS",
        "PIT",
    }

    SUPPORTED_MODALITIES = {
        "BRATS": {
            "T1N",
            "T1C",
            "T2W",
            "T2F",
        },
        "PIT": {
            "T1W",
        },
    }

    # ========================================================
    # STUDY TYPE VALIDATION
    # ========================================================

    @classmethod
    def validate_study_type(
        cls,
        study_type,
    ):
        """
        Validate the study type.
        """

        if not isinstance(
            study_type,
            str,
        ):
            raise ValueError("study_type must be a string.")

        normalized = study_type.strip().upper()

        if normalized not in (cls.SUPPORTED_STUDY_TYPES):
            raise ValueError(
                f"Unsupported study type: "
                f"{study_type}. "
                f"Supported types: "
                f"{sorted(cls.SUPPORTED_STUDY_TYPES)}"
            )

        return normalized

    # ========================================================
    # MODALITY VALIDATION
    # ========================================================

    @classmethod
    def validate_modality(
        cls,
        study_type,
        modality,
    ):
        """
        Validate modality against study type.
        """

        study_type = cls.validate_study_type(study_type)

        if not isinstance(
            modality,
            str,
        ):
            raise ValueError("modality must be a string.")

        normalized = modality.strip().upper()

        allowed = cls.SUPPORTED_MODALITIES[study_type]

        if normalized not in allowed:
            raise ValueError(
                f"Modality {modality} is not valid "
                f"for {study_type}. "
                f"Allowed: {sorted(allowed)}"
            )

        return normalized

    # ========================================================
    # NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_mri_slice(
        mri_slice,
    ):
        """
        Normalize a 2D MRI slice to uint8.

        The resulting image is suitable for PIL conversion.

        MedGemma's processor is responsible for the final
        model-specific image normalization/resizing.
        """

        if not isinstance(
            mri_slice,
            np.ndarray,
        ):
            raise ValueError("MRI slice must be a numpy array.")

        if mri_slice.ndim != 2:
            raise ValueError("MRI slice must be a 2D array.")

        image = mri_slice.astype(np.float32)

        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        min_value = float(image.min())

        max_value = float(image.max())

        if max_value <= min_value:
            return np.zeros(
                image.shape,
                dtype=np.uint8,
            )

        image = (image - min_value) / (max_value - min_value)

        image = (image * 255.0).clip(
            0,
            255,
        )

        return image.astype(np.uint8)

    # ========================================================
    # SLICE → PIL
    # ========================================================

    @classmethod
    def slice_to_pil(
        cls,
        mri_slice,
    ):
        """
        Convert a 2D MRI slice into an RGB PIL image.

        No fixed resize is applied here.
        """

        normalized = cls.normalize_mri_slice(mri_slice)

        image = Image.fromarray(
            normalized,
            mode="L",
        )

        image = image.convert("RGB")

        return image

    # ========================================================
    # STUDY-AWARE SLICE PREPARATION
    # ========================================================

    @classmethod
    def prepare_slice(
        cls,
        mri_slice,
        study_type,
        modality,
        slice_index=None,
    ):
        """
        Prepare an MRI slice while preserving study metadata.

        Parameters
        ----------
        mri_slice : numpy.ndarray
            2D MRI slice.

        study_type : str
            BRATS or PIT.

        modality : str
            BraTS:
                T1N / T1C / T2W / T2F

            PIT:
                T1W

        slice_index : int, optional
            Source slice index.

        Returns
        -------
        dict
            Prepared image and metadata.
        """

        study_type = cls.validate_study_type(study_type)

        modality = cls.validate_modality(
            study_type,
            modality,
        )

        image = cls.slice_to_pil(mri_slice)

        return {
            "image": image,
            "study_type": study_type,
            "modality": modality,
            "slice_index": slice_index,
            "original_size": image.size,
            "format": "RGB",
            "preprocessing": {
                "intensity_normalization": "min-max",
                "output_type": "PIL RGB",
                "model_resize": ("Handled by MedGemma processor"),
            },
        }

    # ========================================================
    # SAVE PREPARED IMAGE
    # ========================================================

    @classmethod
    def save_prepared_image(
        cls,
        prepared_input,
        output_path,
    ):
        """
        Save a prepared MRI image.
        """

        if not isinstance(
            prepared_input,
            dict,
        ):
            raise ValueError("prepared_input must be a dictionary.")

        image = prepared_input.get("image")

        if image is None:
            raise ValueError("prepared_input does not contain an image.")

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            output_path,
            format="PNG",
        )

        return output_path

    # ========================================================
    # LOAD EXISTING IMAGE
    # ========================================================

    @staticmethod
    def load_existing_image(
        image_path,
    ):
        """
        Load an existing MRI image as RGB PIL.
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"MRI image not found: " f"{image_path}")

        return Image.open(image_path).convert("RGB")
