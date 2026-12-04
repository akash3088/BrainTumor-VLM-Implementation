from pathlib import Path
import json
import re
from zipfile import ZipFile, BadZipFile

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from backend.services.swin_inference_service import (
    SwinInferenceService,
)

from backend.services.swin_gradcam import (
    SwinGradCAM,
)

from backend.services.medgemma_backend_integration import (
    MedGemmaBackendIntegration,
)

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best_unified_unet.pt"

STUDIES_ROOT = PROJECT_ROOT / "backend" / "uploads" / "studies"


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (256, 256)

THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# U-NET
# ============================================================


class DoubleConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
    ):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):

        return self.block(x)


class UNet(nn.Module):

    def __init__(
        self,
        in_channels=4,
        out_channels=1,
    ):

        super().__init__()

        self.enc1 = DoubleConv(
            in_channels,
            64,
        )

        self.enc2 = DoubleConv(
            64,
            128,
        )

        self.enc3 = DoubleConv(
            128,
            256,
        )

        self.enc4 = DoubleConv(
            256,
            512,
        )

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(
            512,
            1024,
        )

        self.up4 = nn.ConvTranspose2d(
            1024,
            512,
            2,
            2,
        )

        self.dec4 = DoubleConv(
            1024,
            512,
        )

        self.up3 = nn.ConvTranspose2d(
            512,
            256,
            2,
            2,
        )

        self.dec3 = DoubleConv(
            512,
            256,
        )

        self.up2 = nn.ConvTranspose2d(
            256,
            128,
            2,
            2,
        )

        self.dec2 = DoubleConv(
            256,
            128,
        )

        self.up1 = nn.ConvTranspose2d(
            128,
            64,
            2,
            2,
        )

        self.dec1 = DoubleConv(
            128,
            64,
        )

        self.output = nn.Conv2d(
            64,
            out_channels,
            1,
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat(
                [
                    self.up4(b),
                    e4,
                ],
                dim=1,
            )
        )

        d3 = self.dec3(
            torch.cat(
                [
                    self.up3(d4),
                    e3,
                ],
                dim=1,
            )
        )

        d2 = self.dec2(
            torch.cat(
                [
                    self.up2(d3),
                    e2,
                ],
                dim=1,
            )
        )

        d1 = self.dec1(
            torch.cat(
                [
                    self.up1(d2),
                    e1,
                ],
                dim=1,
            )
        )

        return self.output(d1)


# ============================================================
# UNIFIED SERVICE
# ============================================================


class UnifiedSegmentationService:

    BRATS = (
        "t1c",
        "t1n",
        "t2f",
        "t2w",
    )

    def __init__(self):

        # ====================================================
        # LOAD U-NET
        # ====================================================

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"Unified U-Net checkpoint not found: "
                f"{MODEL_PATH}\n"
                "Copy best_unified_unet.pt "
                "into the models folder."
            )

        self.model = UNet(
            4,
            1,
        ).to(DEVICE)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
        )

        state = (
            checkpoint["model_state_dict"]
            if (
                isinstance(
                    checkpoint,
                    dict,
                )
                and "model_state_dict" in checkpoint
            )
            else checkpoint
        )

        self.model.load_state_dict(state)

        self.model.eval()

        # ====================================================
        # LOAD SWIN
        # ====================================================

        self.swin_service = SwinInferenceService()

        self.gradcam_service = SwinGradCAM(
            swin_service=self.swin_service,
        )

    # ========================================================
    # MODALITY DETECTION
    # ========================================================

    @staticmethod
    def _modality(filename):

        name = filename.lower()

        for modality in UnifiedSegmentationService.BRATS:

            if re.search(
                rf"(^|[-_]){modality}(\.nii|\.nii\.gz)$",
                name,
            ):

                return modality

        # PIT training uses CECor T1w.
        if "cecor" in name and "t1w" in name:

            return "pit_t1w"

        return None

    # ========================================================
    # ZIP INSPECTION
    # ========================================================

    def inspect_zip(
        self,
        zip_path,
        study_id,
    ):

        root = STUDIES_ROOT / study_id / "input"

        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        found = {}

        try:

            with ZipFile(zip_path) as archive:

                for member in archive.namelist():

                    if member.endswith("/"):
                        continue

                    if not member.lower().endswith(
                        (
                            ".nii",
                            ".nii.gz",
                        )
                    ):
                        continue

                    modality = self._modality(Path(member).name)

                    if modality is None:
                        continue

                    if modality in found:

                        raise ValueError(f"Duplicate {modality} volume found.")

                    target = root / Path(member).name

                    with (
                        archive.open(member) as src,
                        open(
                            target,
                            "wb",
                        ) as dst,
                    ):

                        dst.write(src.read())

                    found[modality] = target

        except BadZipFile as exc:

            raise ValueError("Uploaded ZIP is invalid or corrupted.") from exc

        # ====================================================
        # BRATS
        # ====================================================

        if all(modality in found for modality in self.BRATS):

            volumes = {
                modality: nib.load(str(found[modality])) for modality in self.BRATS
            }

            shapes = {modality: tuple(vol.shape) for modality, vol in volumes.items()}

            if len(set(shapes.values())) != 1:

                raise ValueError(f"BraTS modality shape mismatch: {shapes}")

            return {
                "study_id": str(study_id),
                "dataset": "BRATS",
                "study_type": "four_modality",
                "modalities": {
                    modality: {
                        "name": str(found[modality].name),
                        "shape": [int(v) for v in volumes[modality].shape],
                        "voxel_sizes": [
                            float(v) for v in volumes[modality].header.get_zooms()[:3]
                        ],
                    }
                    for modality in self.BRATS
                },
            }

        # ====================================================
        # PIT
        # ====================================================

        if "pit_t1w" in found:

            volume = nib.load(str(found["pit_t1w"]))

            return {
                "study_id": str(study_id),
                "dataset": "PIT",
                "study_type": "single_modality",
                "modalities": {
                    "pit_t1w": {
                        "name": str(found["pit_t1w"].name),
                        "shape": [int(v) for v in volume.shape],
                        "voxel_sizes": [
                            float(v) for v in volume.header.get_zooms()[:3]
                        ],
                    }
                },
            }

        raise ValueError(
            "Unrecognized patient ZIP. "
            "BraTS requires T1n/T1c/T2w/T2f; "
            "PIT requires CECor T1w."
        )

    # ========================================================
    # NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize(volume):

        volume = np.asarray(
            volume,
            dtype=np.float32,
        )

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

        mean = float(nonzero.mean())

        std = float(nonzero.std())

        if std < 1e-8:

            return np.zeros_like(
                volume,
                dtype=np.float32,
            )

        normalized = (volume - mean) / std

        normalized[volume == 0] = 0

        return normalized.astype(np.float32)

    # ========================================================
    # STANDARDIZATION
    # ========================================================

    @staticmethod
    def standardize(x):

        valid = x[np.isfinite(x) & (x != 0)]

        if valid.size == 0:

            return np.zeros_like(
                x,
                dtype=np.float32,
            )

        mean = float(valid.mean())

        std = float(valid.std())

        if std <= 1e-8:

            return np.zeros_like(
                x,
                dtype=np.float32,
            )

        out = (x - mean) / std

        out[~np.isfinite(out)] = 0

        return out.astype(np.float32)

    # ========================================================
    # RESIZE
    # ========================================================

    @staticmethod
    def resize(x):

        return cv2.resize(
            x.astype(np.float32),
            (
                IMAGE_SIZE[1],
                IMAGE_SIZE[0],
            ),
            interpolation=cv2.INTER_LINEAR,
        )

    # ========================================================
    # TUMOR LOCATION
    # ========================================================

    @staticmethod
    def _calculate_tumor_location(
        mask,
        mri_image,
    ):

        mask = np.asarray(
            mask,
            dtype=np.uint8,
        )

        mri_image = np.asarray(
            mri_image,
            dtype=np.float32,
        )

        ys, xs = np.where(mask > 0)

        if len(xs) == 0:

            return "No tumor region detected"

        tumor_x = float(xs.mean())

        tumor_y = float(ys.mean())

        height, width = mask.shape

        finite = np.isfinite(mri_image)

        if not finite.any():

            return "center"

        values = mri_image[finite]

        threshold = float(
            np.percentile(
                values,
                20,
            )
        )

        brain_binary = (mri_image > threshold).astype(np.uint8) * 255

        close_kernel = np.ones(
            (9, 9),
            dtype=np.uint8,
        )

        brain_binary = cv2.morphologyEx(
            brain_binary,
            cv2.MORPH_CLOSE,
            close_kernel,
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            brain_binary,
            connectivity=8,
        )

        brain_mask = None

        if num_labels > 1:

            component_areas = stats[
                1:,
                cv2.CC_STAT_AREA,
            ]

            largest_index = int(np.argmax(component_areas))

            largest_label = largest_index + 1

            largest_area = int(component_areas[largest_index])

            if largest_area >= (height * width * 0.01):

                brain_mask = labels == largest_label

        if brain_mask is not None:

            brain_ys, brain_xs = np.where(brain_mask)

            if len(brain_xs) > 0:

                x_min = float(brain_xs.min())

                x_max = float(brain_xs.max())

                y_min = float(brain_ys.min())

                y_max = float(brain_ys.max())

                brain_width = x_max - x_min

                brain_height = y_max - y_min

                if brain_width > 10 and brain_height > 10:

                    relative_x = (tumor_x - x_min) / brain_width

                    relative_y = (tumor_y - y_min) / brain_height

                    relative_x = float(
                        np.clip(
                            relative_x,
                            0.0,
                            1.0,
                        )
                    )

                    relative_y = float(
                        np.clip(
                            relative_y,
                            0.0,
                            1.0,
                        )
                    )

                    if relative_y < 1.0 / 3.0:

                        row = "upper"

                    elif relative_y < 2.0 / 3.0:

                        row = "middle"

                    else:

                        row = "lower"

                    if relative_x < 1.0 / 3.0:

                        column = "right"

                    elif relative_x < 2.0 / 3.0:

                        column = "center"

                    else:

                        column = "left"

                    if row == "middle" and column == "center":

                        return "center"

                    return f"{row}-{column}"

        if tumor_y < height / 3:

            row = "upper"

        elif tumor_y < (2 * height / 3):

            row = "middle"

        else:

            row = "lower"

        if tumor_x < width / 3:

            column = "left"

        elif tumor_x < (2 * width / 3):

            column = "center"

        else:

            column = "right"

        if row == "middle" and column == "center":

            return "center"

        return f"{row}-{column}"

    # ========================================================
    # PREPARE BRATS
    # ========================================================

    def _prepare_brats(
        self,
        input_root,
    ):

        volumes = {}

        for modality in self.BRATS:

            matches = list(input_root.glob(f"*{modality}*.nii*"))

            if not matches:

                raise FileNotFoundError(f"Missing {modality} volume.")

            volume = np.asarray(
                nib.load(str(matches[0])).dataobj,
                dtype=np.float32,
            )

            volumes[modality] = self.normalize(volume)

        n_slices = volumes["t1n"].shape[2]

        images = []

        for z in range(n_slices):

            images.append(
                np.stack(
                    [
                        self.resize(volumes[modality][:, :, z])
                        for modality in self.BRATS
                    ],
                    axis=0,
                )
            )

        return np.stack(images).astype(np.float32)

    # ========================================================
    # PREPARE PIT
    # ========================================================

    def _prepare_pit(
        self,
        input_root,
    ):

        matches = list(input_root.glob("*cecor*t1w*.nii*"))

        if not matches:

            raise FileNotFoundError("Missing PIT CECor T1w volume.")

        volume = np.asarray(
            nib.load(str(matches[0])).dataobj,
            dtype=np.float32,
        )

        volume = self.standardize(self.normalize(volume))

        images = []

        for i in range(volume.shape[1]):

            slice_2d = self.resize(volume[:, i, :])

            images.append(
                np.repeat(
                    slice_2d[None, :, :],
                    4,
                    axis=0,
                )
            )

        return np.stack(images).astype(np.float32)

    # ========================================================
    # SWIN-SPECIFIC BRATS PREPROCESSING
    # ========================================================

    def _prepare_swin_brats(
        self,
        input_root,
    ):

        volumes = {}

        for modality in self.BRATS:

            matches = list(input_root.glob(f"*{modality}*.nii*"))

            if not matches:

                raise FileNotFoundError(f"Missing {modality} volume.")

            volume = np.asarray(
                nib.load(str(matches[0])).dataobj,
                dtype=np.float32,
            )

            volume = np.nan_to_num(
                volume,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            nonzero = volume[volume != 0]

            if nonzero.size == 0:

                normalized = np.zeros_like(
                    volume,
                    dtype=np.float32,
                )

            else:

                mean = float(nonzero.mean())

                std = float(nonzero.std())

                if std < 1e-8:

                    normalized = np.zeros_like(
                        volume,
                        dtype=np.float32,
                    )

                else:

                    normalized = ((volume - mean) / std).astype(np.float32)

                    normalized[volume == 0] = 0

            volumes[modality] = normalized

        shapes = {volume.shape for volume in volumes.values()}

        if len(shapes) != 1:

            raise RuntimeError(
                "Swin MRI modality volumes have " f"different shapes: {shapes}"
            )

        shape = next(iter(shapes))

        images = []

        for z in range(shape[2]):

            image = np.stack(
                [
                    self.resize(volumes["t1c"][:, :, z]),
                    self.resize(volumes["t1n"][:, :, z]),
                    self.resize(volumes["t2f"][:, :, z]),
                    self.resize(volumes["t2w"][:, :, z]),
                ],
                axis=0,
            )

            images.append(image.astype(np.float32))

        return images

    # ========================================================
    # SWIN CLASSIFICATION
    # ========================================================

    def classify_patient(
        self,
        images,
    ):

        classification = self.swin_service.predict_patient(images)

        probabilities = classification["probabilities"]

        predicted_type = classification["tumor_type"]

        confidence = float(classification["confidence"])

        NO_TUMOR_CONFIDENCE_THRESHOLD = 0.65

        if confidence < NO_TUMOR_CONFIDENCE_THRESHOLD:

            return {
                "tumor_type": "NO TUMOR",
                "predicted_index": int(classification["predicted_index"]),
                "confidence_percent": (confidence * 100.0),
                "status": "no_tumor",
                "model": ("2D Swin Transformer"),
                "classes": [
                    "GLI",
                    "MEN",
                    "PIT",
                ],
                "probabilities": probabilities,
                "total_slices": int(classification["total_slices"]),
            }

        return {
            "tumor_type": predicted_type,
            "predicted_index": int(classification["predicted_index"]),
            "confidence_percent": (confidence * 100.0),
            "status": "tumor_detected",
            "model": ("2D Swin Transformer"),
            "classes": [
                "GLI",
                "MEN",
                "PIT",
            ],
            "probabilities": probabilities,
            "total_slices": int(classification["total_slices"]),
            "slice_predictions": classification["slice_predictions"],
        }

    # ========================================================
    # GRAD-CAM
    # ========================================================

    @staticmethod
    def _refine_gradcam_to_tumor(
        heatmap,
        tumor_mask,
    ):

        cam = np.asarray(
            heatmap,
            dtype=np.float32,
        )

        mask = np.asarray(
            tumor_mask,
            dtype=np.uint8,
        )

        if mask.shape != cam.shape:

            mask = cv2.resize(
                mask,
                (
                    cam.shape[1],
                    cam.shape[0],
                ),
                interpolation=cv2.INTER_NEAREST,
            )

        mask = (mask > 0).astype(np.uint8)

        if not mask.any():

            return np.zeros_like(
                cam,
                dtype=np.float32,
            )

        tumor_values = cam[mask > 0]

        minimum = float(tumor_values.min())

        maximum = float(tumor_values.max())

        focused = np.zeros_like(
            cam,
            dtype=np.float32,
        )

        if maximum > (minimum + 1e-8):

            focused[mask > 0] = (tumor_values - minimum) / (maximum - minimum)

        else:

            focused[mask > 0] = 1.0

        return np.clip(
            focused,
            0.0,
            1.0,
        )

    @staticmethod
    def _create_tumor_focused_overlay(
        image,
        focused_heatmap,
        tumor_mask,
    ):

        base = np.asarray(
            image,
            dtype=np.float32,
        )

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

        base_uint8 = (
            np.clip(
                base,
                0.0,
                1.0,
            )
            * 255.0
        ).astype(np.uint8)

        base_bgr = cv2.cvtColor(
            base_uint8,
            cv2.COLOR_GRAY2BGR,
        )

        heatmap_uint8 = (
            np.clip(
                focused_heatmap,
                0.0,
                1.0,
            )
            * 255.0
        ).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        mask = np.asarray(
            tumor_mask,
            dtype=np.uint8,
        )

        if mask.shape != focused_heatmap.shape:

            mask = cv2.resize(
                mask,
                (
                    focused_heatmap.shape[1],
                    focused_heatmap.shape[0],
                ),
                interpolation=cv2.INTER_NEAREST,
            )

        tumor = mask > 0

        overlay = base_bgr.copy()

        if tumor.any():

            overlay[tumor] = cv2.addWeighted(
                base_bgr[tumor],
                0.45,
                heatmap[tumor],
                0.55,
                0,
            )

        return overlay

    def generate_gradcam(
        self,
        images,
        classification,
        visual_root,
        slice_index=None,
        tumor_mask=None,
    ):

        predicted_index = int(classification["predicted_index"])

        predicted_class = classification["tumor_type"]

        if slice_index is None:

            slice_predictions = classification.get(
                "slice_predictions",
                [],
            )

            candidate_slices = [
                item
                for item in slice_predictions
                if item["predicted_class"] == predicted_class
            ]

            if candidate_slices:

                best_slice_info = max(
                    candidate_slices,
                    key=lambda item: item["confidence_percent"],
                )

                slice_index = int(best_slice_info["slice_number"])

            else:

                slice_index = len(images) // 2

        slice_index = int(slice_index)

        gradcam_result = self.gradcam_service.generate(
            images[slice_index],
            target_class=predicted_index,
        )

        raw_heatmap = np.asarray(
            gradcam_result["heatmap"],
            dtype=np.float32,
        )

        heatmap_path = visual_root / "gradcam_heatmap.png"

        overlay_path = visual_root / "gradcam_overlay.png"

        cv2.imwrite(
            str(heatmap_path),
            cv2.applyColorMap(
                (
                    np.clip(
                        raw_heatmap,
                        0.0,
                        1.0,
                    )
                    * 255.0
                ).astype(np.uint8),
                cv2.COLORMAP_JET,
            ),
        )

        cv2.imwrite(
            str(overlay_path),
            gradcam_result["overlay"],
        )

        result = {
            "available": True,
            "model": ("Swin Transformer + Grad-CAM"),
            "target_class": predicted_class,
            "target_class_index": predicted_index,
            "predicted_class": gradcam_result["predicted_class"],
            "confidence_percent": float(gradcam_result["confidence_percent"]),
            "slice_index": slice_index,
            "slice_number": (slice_index + 1),
            "heatmap": ("visualizations/" "gradcam_heatmap.png"),
            "overlay": ("visualizations/" "gradcam_overlay.png"),
        }

        if tumor_mask is not None:

            focused_heatmap = self._refine_gradcam_to_tumor(
                raw_heatmap,
                tumor_mask,
            )

            focused_overlay = self._create_tumor_focused_overlay(
                (
                    images[slice_index, 0]
                    if isinstance(
                        images,
                        np.ndarray,
                    )
                    else images[slice_index][0]
                ),
                focused_heatmap,
                tumor_mask,
            )

            focused_heatmap_path = visual_root / "gradcam_tumor_focused_heatmap.png"

            focused_overlay_path = visual_root / "gradcam_tumor_focused_overlay.png"

            cv2.imwrite(
                str(focused_heatmap_path),
                cv2.applyColorMap(
                    (
                        np.clip(
                            focused_heatmap,
                            0.0,
                            1.0,
                        )
                        * 255.0
                    ).astype(np.uint8),
                    cv2.COLORMAP_JET,
                ),
            )

            cv2.imwrite(
                str(focused_overlay_path),
                focused_overlay,
            )

            result.update(
                {
                    "tumor_focused": True,
                    "tumor_focused_heatmap": (
                        "visualizations/" "gradcam_tumor_focused_heatmap.png"
                    ),
                    "tumor_focused_overlay": (
                        "visualizations/" "gradcam_tumor_focused_overlay.png"
                    ),
                }
            )

        else:

            result["tumor_focused"] = False

        return result

    # ========================================================
    # RUN STUDY
    # ========================================================

    def run_study(
        self,
        study_id,
    ):

        study_root = STUDIES_ROOT / study_id

        input_root = study_root / "input"

        output_root = study_root / "output"

        visual_root = output_root / "visualizations"

        visual_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        zip_path = study_root / "patient.zip"

        info = self.inspect_zip(
            zip_path,
            study_id,
        )

        # ====================================================
        # PREPROCESS
        # ====================================================

        if info["dataset"] == "PIT":

            images = self._prepare_pit(input_root)

            source_volume = nib.load(str(next(input_root.glob("*cecor*t1w*.nii*"))))

            voxel_sizes = [float(v) for v in source_volume.header.get_zooms()[:3]]

            pixel_area_mm2 = voxel_sizes[0] * voxel_sizes[2]

            slice_thickness_mm = voxel_sizes[1]

        else:

            images = self._prepare_brats(input_root)

            source_volume = nib.load(str(next(input_root.glob("*t1n*.nii*"))))

            voxel_sizes = [float(v) for v in source_volume.header.get_zooms()[:3]]

            pixel_area_mm2 = voxel_sizes[0] * voxel_sizes[1]

            slice_thickness_mm = voxel_sizes[2]

        # ====================================================
        # SWIN CLASSIFICATION
        # ====================================================

        print()
        print("=" * 70)
        print("SWIN PATIENT CLASSIFICATION")
        print("=" * 70)

        if info["dataset"] == "PIT":

            swin_images = images

        else:

            swin_images = self._prepare_swin_brats(input_root)

        classification = self.classify_patient(swin_images)

        # ====================================================
        # NO TUMOR
        # ====================================================

        if classification["status"] == "no_tumor":

            print()
            print("No sufficient tumor-class " "evidence found.")

            result = {
                "available": True,
                "classification": classification,
                "segmentation": {
                    "available": False,
                    "reason": (
                        "No sufficient tumor-class "
                        "evidence from Swin classification."
                    ),
                },
            }

            result = self._make_json_safe(result)

            output_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            with open(
                output_root / "result.json",
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    result,
                    file,
                    indent=2,
                )

            return result

        # ====================================================
        # U-NET SEGMENTATION
        # ====================================================

        predictions = []

        with torch.inference_mode():

            for start in range(
                0,
                len(images),
                16,
            ):

                batch = torch.from_numpy(images[start : start + 16]).float().to(DEVICE)

                logits = self.model(batch)

                probabilities = torch.sigmoid(logits)[:, 0]

                masks = probabilities >= THRESHOLD

                predictions.append(masks.cpu().numpy())

        predictions = np.concatenate(
            predictions,
            axis=0,
        )

        # ====================================================
        # PRIMARY SLICE
        # ====================================================

        areas_pixels = predictions.reshape(
            len(predictions),
            -1,
        ).sum(axis=1)

        best_index = int(np.argmax(areas_pixels))

        best_mask = predictions[best_index].astype(np.uint8)

        best_image = images[
            best_index,
            0,
        ]

        tumor_pixels = int(areas_pixels[best_index])

        tumor_area_mm2 = tumor_pixels * pixel_area_mm2

        approximate_volume_cm3 = tumor_area_mm2 * slice_thickness_mm / 1000.0

        # ====================================================
        # SWIN GRAD-CAM
        # ====================================================

        gradcam = None

        if classification["status"] == "tumor_detected":

            print()
            print("=" * 70)
            print("SWIN GRAD-CAM + " "TUMOR-FOCUSED EXPLANATION")
            print("=" * 70)

            gradcam = self.generate_gradcam(
                swin_images,
                classification,
                visual_root,
                slice_index=best_index,
                tumor_mask=best_mask,
            )

            print(
                "Explained class:",
                gradcam["target_class"],
            )

            print(
                "Selected slice:",
                gradcam["slice_number"],
            )

            print(
                "Grad-CAM confidence:",
                f"{gradcam['confidence_percent']:.2f}%",
            )

            print(
                "Tumor-focused Grad-CAM:",
                gradcam.get(
                    "tumor_focused",
                    False,
                ),
            )

        
        # ====================================================
        # MRI SLICE APPENDIX
        # ====================================================

        mri_slice_root = visual_root / "mri_slices"

        mri_slice_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        for i, image in enumerate(images):
            slice_image = cv2.normalize(
                image[0],
                None,
                0,
                255,
                cv2.NORM_MINMAX,
            ).astype(np.uint8)

            cv2.imwrite(
                str(
                    mri_slice_root
                    / f"slice_{i:03d}.png"
                ),
                slice_image,
            )

        # ====================================================
        # VISUALIZATION
        # ====================================================

        mri = cv2.normalize(
            best_image,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

        mri_bgr = cv2.cvtColor(
            mri,
            cv2.COLOR_GRAY2BGR,
        )

        mask_png = (best_mask * 255).astype(np.uint8)

        overlay = mri_bgr.copy()

        tumor = best_mask.astype(bool)

        if tumor.any():

            red = np.zeros(
                (
                    int(tumor.sum()),
                    3,
                ),
                dtype=np.float32,
            )

            red[:, 2] = 255.0

            overlay[tumor] = (
                0.5 * overlay[tumor].astype(np.float32) + 0.5 * red
            ).astype(np.uint8)

        original_path = visual_root / "original_mri.png"

        mask_path = visual_root / "tumor_mask.png"

        overlay_path = visual_root / "segmentation_overlay.png"

        cv2.imwrite(
            str(original_path),
            mri,
        )

        cv2.imwrite(
            str(mask_path),
            mask_png,
        )

        cv2.imwrite(
            str(overlay_path),
            overlay,
        )

        # ====================================================
        # SAVE ALL MASKS
        # ====================================================

        all_masks = output_root / "masks"

        all_masks.mkdir(
            parents=True,
            exist_ok=True,
        )

        for i, mask in enumerate(predictions):

            cv2.imwrite(
                str(all_masks / f"slice_{i:03d}.png"),
                (mask.astype(np.uint8) * 255),
            )

        # ====================================================
        # VISUALIZATION PATHS
        # ====================================================

        visualization = {
            "mri_image": ("visualizations/" "original_mri.png"),
            "tumor_mask": ("visualizations/" "tumor_mask.png"),
            "segmentation_overlay": ("visualizations/" "segmentation_overlay.png"),
        }

        if gradcam is not None:

            visualization["gradcam_heatmap"] = "visualizations/" "gradcam_heatmap.png"

            visualization["gradcam_overlay"] = "visualizations/" "gradcam_overlay.png"

            if gradcam.get(
                "tumor_focused",
                False,
            ):

                visualization["gradcam_tumor_focused_heatmap"] = (
                    "visualizations/" "gradcam_tumor_focused_heatmap.png"
                )

                visualization["gradcam_tumor_focused_overlay"] = (
                    "visualizations/" "gradcam_tumor_focused_overlay.png"
                )

        # ====================================================
        # FINAL RESULT
        # ====================================================

        result = {
            "available": True,
            "classification": classification,
            "gradcam": (
                gradcam
                if gradcam is not None
                else {
                    "available": False,
                    "message": (
                        "Grad-CAM is not available "
                        "because no tumor-class prediction "
                        "was established."
                    ),
                }
            ),
            "segmentation": {
                "available": True,
                "model": "Unified U-Net",
                "checkpoint": ("models/" "best_unified_unet.pt"),
                "dataset": str(info["dataset"]),
                "input_modality_count": (1 if info["dataset"] == "PIT" else 4),
                "slice_count": int(len(predictions)),
                "predicted_tumor_slices": int((areas_pixels > 0).sum()),
                "primary_slice_index": int(best_index),
                "tumor_analysis": {
                    "tumor_area_mm2": float(tumor_area_mm2),
                    "tumor_area_percent": float(
                        100.0 * tumor_pixels / (IMAGE_SIZE[0] * IMAGE_SIZE[1])
                    ),
                    "approximate_slice_volume_cm3": float(approximate_volume_cm3),
                    "approximate_location": (
                        self._calculate_tumor_location(
                            best_mask,
                            best_image,
                        )
                    ),
                    "tumor_area_pixels": int(tumor_pixels),
                    "slice_thickness_mm": float(slice_thickness_mm),
                    "pixel_area_mm2": float(pixel_area_mm2),
                },
                "visualization": visualization,
            },
        }

        # ====================================================
        # MEDGEMMA BACKEND INTEGRATION
        # PHASE 6.21
        # ====================================================

        print()
        print("=" * 70)
        print("MEDGEMMA BACKEND INTEGRATION")
        print("=" * 70)

        try:

            medgemma_result = MedGemmaBackendIntegration.run(
                analysis_result=result,
                output_directory=output_root,
            )

            result["medgemma"] = medgemma_result

            print("MedGemma backend integration: SUCCESS")

            if medgemma_result.get("report_path"):

                print(
                    "Report:",
                    medgemma_result["report_path"],
                )

        except Exception as exc:

            print("MedGemma backend integration failed:" f" {exc}")

            result["medgemma"] = {
                "available": False,
                "success": False,
                "error": str(exc),
            }

        # ====================================================
        # JSON SAFE
        # ====================================================

        result = self._make_json_safe(result)

        # ====================================================
        # SAVE FINAL RESULT
        # ====================================================

        with open(
            output_root / "result.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=2,
            )

        print()
        print("=" * 70)
        print("STUDY ANALYSIS COMPLETE")
        print("=" * 70)

        return result

    # ========================================================
    # JSON SAFETY
    # ========================================================

    @classmethod
    def _make_json_safe(
        cls,
        value,
    ):

        if isinstance(
            value,
            dict,
        ):

            return {str(key): cls._make_json_safe(item) for key, item in value.items()}

        if isinstance(
            value,
            list,
        ):

            return [cls._make_json_safe(item) for item in value]

        if isinstance(
            value,
            tuple,
        ):

            return [cls._make_json_safe(item) for item in value]

        if isinstance(
            value,
            np.ndarray,
        ):

            return [cls._make_json_safe(item) for item in value.tolist()]

        if isinstance(
            value,
            np.generic,
        ):

            return value.item()

        if torch.is_tensor(value):

            if value.ndim == 0:

                return value.item()

            return value.detach().cpu().tolist()

        if isinstance(
            value,
            Path,
        ):

            return str(value)

        return value

    # ========================================================
    # GET RESULT
    # ========================================================

    def get_result(
        self,
        study_id,
    ):

        path = STUDIES_ROOT / study_id / "output" / "result.json"

        if not path.exists():

            raise FileNotFoundError("No analysis result exists " "for this study.")

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)
