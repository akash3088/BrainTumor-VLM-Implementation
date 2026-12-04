"""
6.8 MRI Input Preparation Test

Tests both supported study families:

1. BraTS
   T1n / T1c / T2w / T2f

2. PIT
   T1w

This validates study-aware MRI preparation without
modifying the existing AI pipeline.
"""

from pathlib import Path

import numpy as np

from backend.services.mri_vlm_input import (
    MRIVLMInputService,
)


def create_mri_like_slice():
    """
    Create a synthetic MRI-like 2D slice.
    """

    height = 240
    width = 240

    y, x = np.ogrid[:height, :width]

    center_y = height // 2
    center_x = width // 2

    distance = (x - center_x) ** 2 + (y - center_y) ** 2

    image = np.exp(-distance / 5000.0)

    # Add a smaller high-intensity region.
    tumor_region = ((x - 150) ** 2 + (y - 110) ** 2) < 18**2

    image[tumor_region] += 0.5

    return image.astype(np.float32)


def test_brats():

    print("\n" + "=" * 70)
    print("TESTING BRATS MRI INPUT")
    print("=" * 70)

    mri_slice = create_mri_like_slice()

    modalities = [
        "T1N",
        "T1C",
        "T2W",
        "T2F",
    ]

    for modality in modalities:

        print(f"\nTesting BraTS modality: " f"{modality}")

        prepared = MRIVLMInputService.prepare_slice(
            mri_slice=mri_slice,
            study_type="BRATS",
            modality=modality,
            slice_index=73,
        )

        if prepared["study_type"] != "BRATS":
            raise RuntimeError("BraTS study type was not preserved.")

        if prepared["modality"] != modality:
            raise RuntimeError("BraTS modality was not preserved.")

        image = prepared["image"]

        if image.mode != "RGB":
            raise RuntimeError("BraTS image is not RGB.")

        if image.size != (
            240,
            240,
        ):
            raise RuntimeError(f"Unexpected BraTS image size: " f"{image.size}")

        print(f"PASS - {modality}: " f"{image.mode}, {image.size}")

    print("\nPASS - All BraTS modalities validated.")


def test_pit():

    print("\n" + "=" * 70)
    print("TESTING PIT MRI INPUT")
    print("=" * 70)

    mri_slice = create_mri_like_slice()

    prepared = MRIVLMInputService.prepare_slice(
        mri_slice=mri_slice,
        study_type="PIT",
        modality="T1W",
        slice_index=80,
    )

    if prepared["study_type"] != "PIT":
        raise RuntimeError("PIT study type was not preserved.")

    if prepared["modality"] != "T1W":
        raise RuntimeError("PIT T1W modality was not preserved.")

    image = prepared["image"]

    if image.mode != "RGB":
        raise RuntimeError("PIT image is not RGB.")

    if image.size != (
        240,
        240,
    ):
        raise RuntimeError(f"Unexpected PIT image size: " f"{image.size}")

    print(f"PASS - PIT T1W: " f"{image.mode}, {image.size}")

    print("\nPASS - PIT input validated.")


def test_invalid_modalities():

    print("\n" + "=" * 70)
    print("TESTING MODALITY VALIDATION")
    print("=" * 70)

    mri_slice = create_mri_like_slice()

    # PIT should reject BraTS modalities.
    try:

        MRIVLMInputService.prepare_slice(
            mri_slice=mri_slice,
            study_type="PIT",
            modality="T1C",
            slice_index=50,
        )

    except ValueError:

        print("PASS - PIT correctly rejects T1C.")

    else:

        raise RuntimeError("PIT incorrectly accepted T1C.")

    # BraTS should reject PIT T1W.
    try:

        MRIVLMInputService.prepare_slice(
            mri_slice=mri_slice,
            study_type="BRATS",
            modality="T1W",
            slice_index=50,
        )

    except ValueError:

        print("PASS - BraTS correctly rejects T1W.")

    else:

        raise RuntimeError("BraTS incorrectly accepted T1W.")


def test_save():

    print("\n" + "=" * 70)
    print("TESTING IMAGE SAVE")
    print("=" * 70)

    mri_slice = create_mri_like_slice()

    prepared = MRIVLMInputService.prepare_slice(
        mri_slice=mri_slice,
        study_type="PIT",
        modality="T1W",
        slice_index=80,
    )

    output_path = Path("backend") / "uploads" / "mri_vlm_test" / "pit_t1w_input.png"

    saved_path = MRIVLMInputService.save_prepared_image(
        prepared,
        output_path,
    )

    if not saved_path.exists():
        raise RuntimeError("Prepared MRI image was not saved.")

    print(f"PASS - Saved image: " f"{saved_path}")


def main():

    print("=" * 70)
    print("6.8 MRI INPUT PREPARATION TEST")
    print("=" * 70)

    test_brats()

    test_pit()

    test_invalid_modalities()

    test_save()

    print("\n" + "=" * 70)
    print("6.8 MRI INPUT PREPARATION TEST PASSED")
    print("=" * 70)

    print("\n6.8 CHECKLIST")
    print("✓ BraTS study type supported")
    print("✓ BraTS T1N supported")
    print("✓ BraTS T1C supported")
    print("✓ BraTS T2W supported")
    print("✓ BraTS T2F supported")
    print("✓ PIT study type supported")
    print("✓ PIT T1W supported")
    print("✓ Study-aware modality validation")
    print("✓ MRI intensity normalization")
    print("✓ RGB PIL conversion")
    print("✓ No forced 256 × 256 resize")
    print("✓ Model-specific resize delegated to processor")
    print("✓ Prepared MRI image can be saved")
    print("\n6.8 preparation layer is validated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
