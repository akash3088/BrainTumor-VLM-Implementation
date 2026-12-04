from pathlib import Path
import shutil
import tempfile
import zipfile

import cv2
import nibabel as nib
import numpy as np

from backend.services.swin_gradcam import SwinGradCAM
from backend.services.swin_inference_service import SwinInferenceService

# ============================================================
# PATHS
# ============================================================

TEST_ZIP = Path(r"D:\Desktop\test\men\BraTS-MEN-00027-000.zip")

OUTPUT_DIR = Path(r"D:\Desktop\BrainTumor-VLM-Implementation\models\gradcam_test")


# ============================================================
# MRI MODALITIES
# ============================================================

MODALITIES = {
    "t1n": ["t1n", "T1n"],
    "t1c": ["t1c", "T1c"],
    "t2w": ["t2w", "T2w"],
    "t2f": ["t2f", "T2f", "flair", "FLAIR"],
}


# ============================================================
# FIND NIFTI
# ============================================================


def find_modality_file(root, keywords):

    candidates = []

    for file in root.rglob("*.nii.gz"):

        name = file.name.lower()

        for keyword in keywords:

            if keyword.lower() in name:

                candidates.append(file)

                break

    if not candidates:

        return None

    return candidates[0]


# ============================================================
# LOAD + NORMALIZE
# ============================================================


def load_and_normalize(path):

    nii = nib.load(str(path))

    volume = nii.get_fdata(dtype=np.float32)

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    nonzero = volume[volume != 0]

    if nonzero.size == 0:

        return np.zeros_like(
            volume,
            dtype=np.float32,
        )

    mean = nonzero.mean()

    std = nonzero.std()

    if std < 1e-8:

        return np.zeros_like(
            volume,
            dtype=np.float32,
        )

    normalized = (volume - mean) / std

    normalized[volume == 0] = 0

    return normalized.astype(np.float32)


# ============================================================
# BUILD 4-CHANNEL SLICES
# ============================================================


def create_patient_slices(root):

    volumes = {}

    print()
    print("MRI volumes:")

    for modality, keywords in MODALITIES.items():

        path = find_modality_file(
            root,
            keywords,
        )

        if path is None:

            raise FileNotFoundError(f"Could not find {modality} volume.")

        print(f"  {modality}: {path.name}")

        volume = load_and_normalize(path)

        volumes[modality] = volume

        print(f"  {modality} shape: " f"{volume.shape}")

    shapes = {volume.shape for volume in volumes.values()}

    if len(shapes) != 1:

        raise RuntimeError("MRI modality shapes do not match.")

    shape = next(iter(shapes))

    slices = []

    for z in range(shape[2]):

        image = np.stack(
            [
                volumes["t1n"][:, :, z],
                volumes["t1c"][:, :, z],
                volumes["t2w"][:, :, z],
                volumes["t2f"][:, :, z],
            ],
            axis=0,
        )

        slices.append(image.astype(np.float32))

    return slices


# ============================================================
# SAVE HEATMAP
# ============================================================


def save_heatmap(
    heatmap,
    output_path,
):

    heatmap_uint8 = (
        np.clip(
            heatmap,
            0.0,
            1.0,
        )
        * 255.0
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    cv2.imwrite(
        str(output_path),
        colored,
    )


# ============================================================
# MAIN
# ============================================================


def main():

    print("=" * 70)
    print("SWIN GRAD-CAM REAL MRI TEST")
    print("=" * 70)

    print()
    print(
        "ZIP:",
        TEST_ZIP,
    )

    if not TEST_ZIP.exists():

        raise FileNotFoundError(f"Test ZIP not found:\n{TEST_ZIP}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Temporary extraction
    # --------------------------------------------------------

    temp_root = Path(tempfile.mkdtemp(prefix="swin_gradcam_"))

    try:

        with zipfile.ZipFile(
            TEST_ZIP,
            "r",
        ) as archive:

            archive.extractall(temp_root)

        print()
        print(
            "Extracted to:",
            temp_root,
        )

        # ----------------------------------------------------
        # Build exact 4-channel patient slices.
        # ----------------------------------------------------

        slices = create_patient_slices(temp_root)

        print()
        print("Total slices:", len(slices))

        # ----------------------------------------------------
        # Load existing Swin.
        # ----------------------------------------------------

        service = SwinInferenceService()

        gradcam = SwinGradCAM(swin_service=service)

        # ----------------------------------------------------
        # First determine the patient's predicted class.
        # ----------------------------------------------------

        patient_result = service.predict_patient(slices)

        target_class = patient_result["predicted_index"]

        print()
        print(
            "Patient prediction:",
            patient_result["tumor_type"],
        )

        print(
            "Patient confidence:",
            f"{patient_result['confidence_percent']:.2f}%",
        )

        print()
        print(
            "Generating Grad-CAM for:",
            patient_result["tumor_type"],
        )

        # ----------------------------------------------------
        # Select the slice with the strongest confidence for
        # the patient's predicted class.
        # ----------------------------------------------------

        best_slice_index = None
        best_confidence = -1.0

        for index, image in enumerate(slices):

            result = gradcam.generate(
                image,
                target_class=target_class,
            )

            confidence = result["probabilities"][patient_result["tumor_type"]]

            if confidence > best_confidence:

                best_confidence = confidence

                best_slice_index = index

        print()
        print(
            "Selected slice:",
            best_slice_index,
        )

        print(
            "Slice target confidence:",
            f"{best_confidence * 100:.2f}%",
        )

        # ----------------------------------------------------
        # Generate final Grad-CAM for selected slice.
        # ----------------------------------------------------

        selected_image = slices[best_slice_index]

        result = gradcam.generate(
            selected_image,
            target_class=target_class,
        )

        # ----------------------------------------------------
        # Save files.
        # ----------------------------------------------------

        heatmap_path = OUTPUT_DIR / "gradcam_heatmap.png"

        overlay_path = OUTPUT_DIR / "gradcam_overlay.png"

        save_heatmap(
            result["heatmap"],
            heatmap_path,
        )

        cv2.imwrite(
            str(overlay_path),
            result["overlay"],
        )

        # ----------------------------------------------------
        # Save grayscale MRI used for the overlay.
        # ----------------------------------------------------

        base = selected_image[0]

        base = np.nan_to_num(
            base,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        minimum = float(base.min())

        maximum = float(base.max())

        if maximum > minimum:

            base = (base - minimum) / (maximum - minimum)

        else:

            base = np.zeros_like(
                base,
                dtype=np.float32,
            )

        original_path = OUTPUT_DIR / "original_mri.png"

        cv2.imwrite(
            str(original_path),
            (base * 255.0).astype(np.uint8),
        )

        # ----------------------------------------------------
        # Final information.
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("GRAD-CAM RESULT")
        print("=" * 70)

        print(
            "Predicted class:",
            result["predicted_class"],
        )

        print(
            "Explained class:",
            result["target_class_name"],
        )

        print(
            "Confidence:",
            f"{result['confidence_percent']:.2f}%",
        )

        print()
        print(
            "Heatmap:",
            heatmap_path,
        )

        print(
            "Overlay:",
            overlay_path,
        )

        print(
            "Original MRI:",
            original_path,
        )

        print()
        print(
            "Heatmap shape:",
            result["heatmap"].shape,
        )

        print(
            "Heatmap min:",
            f"{result['heatmap'].min():.6f}",
        )

        print(
            "Heatmap max:",
            f"{result['heatmap'].max():.6f}",
        )

        print()
        print("=" * 70)
        print("5.4 GRAD-CAM GENERATION PASSED")
        print("=" * 70)

    finally:

        shutil.rmtree(
            temp_root,
            ignore_errors=True,
        )


if __name__ == "__main__":

    main()
