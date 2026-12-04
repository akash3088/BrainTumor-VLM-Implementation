from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SWIN_CHECKPOINT = PROJECT_ROOT / "models" / "best_swin.pt"


# ============================================================
# SWIN CONFIGURATION
# ============================================================

MODEL_NAME = "swin_tiny_patch4_window7_224"

INPUT_CHANNELS = 4
IMAGE_SIZE = 256

CLASS_NAMES = {
    0: "GLI",
    1: "MEN",
    2: "PIT",
}


# ============================================================
# SERVICE
# ============================================================


class SwinInferenceService:
    """
    Inference service for the trained 2D Swin Transformer.

    This reproduces the model configuration used during
    classification training.

    Input:
        [4, H, W]

    Output:
        GLI / MEN / PIT probabilities
    """

    def __init__(self):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None

        self._load_model()

    # ========================================================
    # LOAD MODEL
    # ========================================================

    def _load_model(self):

        if not SWIN_CHECKPOINT.exists():

            raise FileNotFoundError("Swin checkpoint not found:\n" f"{SWIN_CHECKPOINT}")

        print()
        print("=" * 70)
        print("LOADING SWIN CLASSIFICATION MODEL")
        print("=" * 70)

        print(
            "Checkpoint:",
            SWIN_CHECKPOINT,
        )

        print(
            "Device    :",
            self.device,
        )

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # This MUST match the model used during training.
        # ----------------------------------------------------

        self.model = timm.create_model(
            MODEL_NAME,
            pretrained=False,
            in_chans=INPUT_CHANNELS,
            num_classes=3,
            img_size=IMAGE_SIZE,
        )

        checkpoint = torch.load(
            SWIN_CHECKPOINT,
            map_location=self.device,
            weights_only=False,
        )

        # ----------------------------------------------------
        # Our training checkpoint stores the model weights
        # under "model_state_dict".
        # ----------------------------------------------------

        if "model_state_dict" not in checkpoint:

            raise RuntimeError(
                "Invalid Swin checkpoint. " "'model_state_dict' was not found."
            )

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.model.to(self.device)

        self.model.eval()

        print(
            "Model architecture:",
            MODEL_NAME,
        )

        print(
            "Input channels     :",
            INPUT_CHANNELS,
        )

        print(
            "Input size         :",
            f"{IMAGE_SIZE} x {IMAGE_SIZE}",
        )

        print(
            "Classes            :",
            "GLI / MEN / PIT",
        )

        if "epoch" in checkpoint:

            print(
                "Checkpoint epoch   :",
                checkpoint["epoch"],
            )

        if "best_validation_accuracy" in checkpoint:

            print(
                "Best validation acc:",
                f"{float(checkpoint['best_validation_accuracy']) * 100:.2f}%",
            )

        print("Swin model loaded successfully.")

        print("=" * 70)

    # ========================================================
    # PREPARE IMAGE
    # ========================================================

    @staticmethod
    def prepare_image(image):
        """
        Convert a numpy MRI image into the exact tensor format
        expected by the trained Swin model.

        Expected input:
            [4, H, W]

        Returns:
            [1, 4, 256, 256]
        """

        image = np.asarray(
            image,
            dtype=np.float32,
        )

        image = np.squeeze(image)

        if image.ndim != 3:

            raise ValueError(
                "Swin expects a 3D image in "
                "[C, H, W] format. "
                f"Received shape: {image.shape}"
            )

        if image.shape[0] != 4:

            raise ValueError(
                "Swin expects exactly 4 input channels. " f"Received: {image.shape[0]}"
            )

        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        tensor = torch.from_numpy(image.copy()).float()

        # ----------------------------------------------------
        # The trained preprocessing produces 256x256 slices.
        #
        # Keep the same dimensions during inference.
        # ----------------------------------------------------

        if tensor.shape[-2:] != (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ):

            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        tensor = tensor.unsqueeze(0)

        return tensor

    # ========================================================
    # SINGLE SLICE PREDICTION
    # ========================================================

    @torch.no_grad()
    def predict_slice(self, image):

        tensor = self.prepare_image(image).to(
            self.device,
            non_blocking=True,
        )

        logits = self.model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

        predicted_index = int(torch.argmax(probabilities).item())

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(probabilities[predicted_index].item())

        probability_dict = {
            CLASS_NAMES[index]: float(probabilities[index].item()) for index in range(3)
        }

        return {
            "predicted_class": predicted_class,
            "predicted_index": predicted_index,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": probability_dict,
        }

    # ========================================================
    # MULTI-SLICE / PATIENT PREDICTION
    # ========================================================

    @torch.no_grad()
    def predict_patient(self, images):

        if images is None or len(images) == 0:

            raise ValueError("No MRI slices were supplied " "for Swin classification.")

        prepared = []

        for image in images:

            tensor = self.prepare_image(image)

            prepared.append(tensor.squeeze(0))

        batch = torch.stack(
            prepared,
            dim=0,
        ).to(
            self.device,
            non_blocking=True,
        )

        logits = self.model(batch)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        # ----------------------------------------------------
        # Aggregate probabilities across all slices.
        #
        # We average class probabilities instead of simply
        # counting hard predictions.
        # ----------------------------------------------------

        aggregated = probabilities.mean(dim=0)

        predicted_index = int(torch.argmax(aggregated).item())

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(aggregated[predicted_index].item())

        class_probabilities = {
            CLASS_NAMES[index]: float(aggregated[index].item()) for index in range(3)
        }

        slice_predictions = []

        for index in range(probabilities.shape[0]):

            slice_probabilities = probabilities[index]

            slice_index = int(torch.argmax(slice_probabilities).item())

            slice_predictions.append(
                {
                    "slice_number": index,
                    "predicted_class": CLASS_NAMES[slice_index],
                    "confidence_percent": float(
                        slice_probabilities[slice_index].item() * 100.0
                    ),
                }
            )

        return {
            "tumor_type": predicted_class,
            "predicted_index": predicted_index,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": class_probabilities,
            "total_slices": len(images),
            "slice_predictions": slice_predictions,
        }


# ============================================================
# QUICK TEST
# ============================================================


if __name__ == "__main__":

    print("=" * 70)
    print("SWIN INFERENCE SERVICE TEST")
    print("=" * 70)

    service = SwinInferenceService()

    print()
    print("Swin inference service initialized successfully.")
    print()
    print("Checkpoint:")
    print(SWIN_CHECKPOINT)

    print()
    print("Ready for web integration.")
