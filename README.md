# BrainTumor-VLM — Implementation Project

This is the simplified **model + web implementation** project.

The original preprocessing/training project remains separate.

## Included

- Old frontend copied from `frontend_7_13_integrated.zip`
- New Flask backend
- New unified U-Net inference service
- API compatible with the old frontend
- Output visualization and binary tumor mask
- Placeholder `models/` directory for the trained checkpoint

## Model

Copy:

    best_unified_unet.pt

into:

    models/best_unified_unet.pt

This is the **new unified GLI + MEN + PIT U-Net** checkpoint.

## Input

Upload one original patient ZIP.

BraTS:
- T1n
- T1c
- T2w
- T2f

PIT:
- CECor T1w

The web application uses the original NIfTI volumes for inference. It does not require the training `.npy` files.

## Run

From this project root:

    python -m backend.app

Then open:

    http://127.0.0.1:5000/

## Current scope

Segmentation only.

Classification is intentionally not implemented yet. The API returns a neutral classification object so the old frontend can continue working until the 2D Swin classification model is added.

## Important

Do not copy the old segmentation checkpoint into this project.

Only the unified checkpoint should be used:

    models/best_unified_unet.pt
