from pathlib import Path
import sys
import zipfile
import tempfile
import shutil

import numpy as np
import nibabel as nib

from backend.services.swin_inference_service import SwinInferenceService

# ============================================================
# PATHS
# ============================================================

TEST_ROOT = Path(r"D:\Desktop\test\NON")

ZIP_FILES = [
    TEST_ROOT / "BraTS-GLI-01033-000.zip",
    # TEST_ROOT / "BraTS-MEN-00032-000.zip",
    # TEST_ROOT / "BraTS-MEN-00033-000.zip",
    # TEST_ROOT / "BraTS-MEN-00045-000.zip",
    # TEST_ROOT / "BraTS-MEN-00047-000.zip",
    # TEST_ROOT / "BraTS-MEN-00048-000.zip",
    # TEST_ROOT / "BraTS-MEN-00052-000.zip",
    # TEST_ROOT / "BraTS-MEN-00053-000.zip",
    # TEST_ROOT / "BraTS-MEN-00031-000.zip",
]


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
# LOAD BRATS VOLUME
# ============================================================


def load_volume(path):

    nii = nib.load(str(path))

    volume = nii.get_fdata(dtype=np.float32)

    return volume


# ============================================================
# NORMALIZATION
# ============================================================


def normalize_volume(volume):

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    nonzero = volume[volume != 0]

    if nonzero.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    mean = nonzero.mean()
    std = nonzero.std()

    if std < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    normalized = (volume - mean) / std

    normalized[volume == 0] = 0

    return normalized.astype(np.float32)


# ============================================================
# BUILD 4-CHANNEL SLICES
# ============================================================


def create_patient_slices(extracted_root):

    paths = {}

    for modality, keywords in MODALITIES.items():

        path = find_modality_file(
            extracted_root,
            keywords,
        )

        if path is None:

            raise FileNotFoundError(
                f"Could not find {modality} MRI volume " f"inside {extracted_root}"
            )

        paths[modality] = path

    print()
    print("MRI volumes:")

    for modality, path in paths.items():

        print(f"  {modality}: {path.name}")

    volumes = {}

    for modality, path in paths.items():

        volume = load_volume(path)

        volumes[modality] = normalize_volume(volume)

        print(f"  {modality} shape: " f"{volumes[modality].shape}")

    shapes = {volume.shape for volume in volumes.values()}

    if len(shapes) != 1:

        raise RuntimeError("MRI modality volumes have different shapes: " f"{shapes}")

    shape = next(iter(shapes))

    slices = []

    # --------------------------------------------------------
    # BraTS volumes are generally:
    #
    #     H × W × Z
    #
    # Convert every axial slice into:
    #
    #     4 × H × W
    # --------------------------------------------------------

    for z in range(shape[2]):

        image = np.stack(
            [
                volumes["t1c"][:, :, z],
                volumes["t1n"][:, :, z],
                volumes["t2f"][:, :, z],
                volumes["t2w"][:, :, z],
            ],
            axis=0,
        )

        slices.append(image.astype(np.float32))

    return slices


# ============================================================
# TEST ONE ZIP
# ============================================================


def test_zip(service, zip_path):

    print()
    print("=" * 70)
    print("TESTING")
    print("=" * 70)

    print(
        "ZIP:",
        zip_path.name,
    )

    if not zip_path.exists():

        print("ERROR: ZIP file does not exist.")

        return

    temp_root = Path(tempfile.mkdtemp(prefix="swin_test_"))

    try:

        with zipfile.ZipFile(
            zip_path,
            "r",
        ) as archive:

            archive.extractall(temp_root)

        print(
            "Extracted to:",
            temp_root,
        )

        slices = create_patient_slices(temp_root)

        print()
        print(
            "Total MRI slices:",
            len(slices),
        )

        # ----------------------------------------------------
        # Run Swin only
        # ----------------------------------------------------

        result = service.predict_patient(slices)

        probabilities = result["probabilities"]

        print()
        print("-" * 70)
        print("SWIN PATIENT RESULT")
        print("-" * 70)

        print(f"GLI : {probabilities['GLI'] * 100:.2f}%")

        print(f"MEN : {probabilities['MEN'] * 100:.2f}%")

        print(f"PIT : {probabilities['PIT'] * 100:.2f}%")

        print()

        print(
            "Predicted :",
            result["tumor_type"],
        )

        print("Confidence:", f"{result['confidence_percent']:.2f}%")

        # ----------------------------------------------------
        # Hard prediction counts
        # ----------------------------------------------------

        counts = {
            "GLI": 0,
            "MEN": 0,
            "PIT": 0,
        }

        for prediction in result["slice_predictions"]:

            counts[prediction["predicted_class"]] += 1

        print()
        print("Slice hard-prediction counts:")

        print(f"  GLI: {counts['GLI']}")

        print(f"  MEN: {counts['MEN']}")

        print(f"  PIT: {counts['PIT']}")

        # ----------------------------------------------------
        # Percentage of hard predictions
        # ----------------------------------------------------

        total = len(result["slice_predictions"])

        print()
        print("Slice hard-prediction percentages:")

        for class_name in [
            "GLI",
            "MEN",
            "PIT",
        ]:

            percentage = counts[class_name] / total * 100.0

            print(f"  {class_name}: " f"{percentage:.2f}%")

    except Exception as exc:

        print()
        print(
            "ERROR:",
            type(exc).__name__,
            ":",
            str(exc),
        )

    finally:

        shutil.rmtree(
            temp_root,
            ignore_errors=True,
        )


# ============================================================
# MAIN
# ============================================================


def main():

    print("=" * 70)
    print("SWIN ZIP-ONLY PATIENT DIAGNOSTIC")
    print("=" * 70)

    print()
    print(
        "Model:",
        "models/best_swin.pt",
    )

    print()
    print("Testing MEN patient ZIP files:")

    for zip_path in ZIP_FILES:

        print(
            " -",
            zip_path.name,
        )

    service = SwinInferenceService()

    for zip_path in ZIP_FILES:

        test_zip(
            service,
            zip_path,
        )

    print()
    print("=" * 70)
    print("SWIN ZIP DIAGNOSTIC COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
