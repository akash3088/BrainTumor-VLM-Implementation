import json
import re
import uuid
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file

from backend.services.unified_segmentation_service import (
    UnifiedSegmentationService,
    STUDIES_ROOT,
)

from backend.services.pdf_report_service import (
    PDFReportService,
)

# ============================================================
# BLUEPRINT
# ============================================================

unified_segmentation_bp = Blueprint(
    "unified_segmentation",
    __name__,
    url_prefix="/api",
)


# ============================================================
# SERVICE
# ============================================================

_service = None
_pdf_service = None


def service():

    global _service

    if _service is None:

        _service = UnifiedSegmentationService()

    return _service


def pdf_service():

    global _pdf_service

    if _pdf_service is None:

        _pdf_service = PDFReportService()

    return _pdf_service


# ============================================================
# ERROR RESPONSE
# ============================================================


def error(
    message,
    code=400,
):

    return (
        jsonify(
            {
                "status": "error",
                "message": str(message),
            }
        ),
        code,
    )


# ============================================================
# UPLOAD
# ============================================================


@unified_segmentation_bp.post("/upload/study")
def upload_study():

    uploaded = request.files.get("file")

    if uploaded is None or not uploaded.filename:

        return error("Please upload one patient ZIP file.")

    if not uploaded.filename.lower().endswith(".zip"):

        return error("Only patient ZIP files are accepted.")

    study_id = uuid.uuid4().hex

    study_root = STUDIES_ROOT / study_id

    study_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    zip_path = study_root / "patient.zip"

    uploaded.save(str(zip_path))

    try:

        result = service().inspect_zip(
            zip_path,
            study_id,
        )

        return jsonify(
            {
                "status": "success",
                "study": result,
                "file": {
                    "original_name": uploaded.filename,
                },
            }
        )

    except Exception as exc:

        print("\n" + "=" * 70)
        print("UPLOAD/ZIP PROCESSING ERROR")
        print("=" * 70)

        print(
            type(exc).__name__,
            ":",
            str(exc),
        )

        print("=" * 70)

        return error(
            str(exc),
            422,
        )


# ============================================================
# RUN ANALYSIS
# ============================================================


@unified_segmentation_bp.post("/analysis/<study_id>")
def analyze(study_id):

    try:

        result = service().run_study(study_id)

        return jsonify(
            {
                "status": "success",
                "study_id": study_id,
                "classification": result.get(
                    "classification",
                    {
                        "tumor_type": None,
                        "confidence_percent": None,
                    },
                ),
                "gradcam": result.get(
                    "gradcam",
                    {
                        "available": False,
                    },
                ),
                "segmentation": result.get(
                    "segmentation",
                    {
                        "available": False,
                    },
                ),
            }
        )

    except Exception as exc:

        print("\n" + "=" * 70)
        print("ANALYSIS ERROR")
        print("=" * 70)

        print(
            type(exc).__name__,
            ":",
            str(exc),
        )

        print("=" * 70)

        return error(
            str(exc),
            422,
        )


# ============================================================
# GET EXISTING ANALYSIS
# ============================================================


@unified_segmentation_bp.get("/analysis/<study_id>")
def get_analysis(study_id):

    try:

        result = service().get_result(study_id)

        return jsonify(
            {
                "status": "success",
                "study_id": study_id,
                "classification": result.get(
                    "classification",
                    {
                        "tumor_type": None,
                        "confidence_percent": None,
                    },
                ),
                "gradcam": result.get(
                    "gradcam",
                    {
                        "available": False,
                    },
                ),
                "segmentation": result.get(
                    "segmentation",
                    {
                        "available": False,
                    },
                ),
            }
        )

    except Exception as exc:

        return error(
            str(exc),
            404,
        )


# ============================================================
# MEDGEMMA REPORT API
# PHASE 6.22
# ============================================================
#
# Endpoint:
#
#   GET /api/analysis/report?study_id=<study_id>
#
# Reads the report persisted by Phase 6.21:
#
#   backend/
#       uploads/
#           studies/
#               <study_id>/
#                   output/
#                       report.json
#
# This endpoint does NOT generate a new report.
# It only returns the already validated/persisted report.
#
# ============================================================


@unified_segmentation_bp.get("/analysis/report")
def get_medgemma_report():

    # --------------------------------------------------------
    # Get study ID
    # --------------------------------------------------------

    study_id = request.args.get(
        "study_id",
        type=str,
    )

    if not study_id:

        return error(
            "study_id is required.",
            400,
        )

    study_id = study_id.strip()

    # --------------------------------------------------------
    # Validate study ID
    #
    # Study IDs are generated using uuid.uuid4().hex,
    # therefore only hexadecimal characters are expected.
    # --------------------------------------------------------

    if len(study_id) != 32 or any(
        character not in "0123456789abcdefABCDEF" for character in study_id
    ):

        return error(
            "Invalid study_id.",
            400,
        )

    # --------------------------------------------------------
    # Build report path
    # --------------------------------------------------------

    study_root = (STUDIES_ROOT / study_id).resolve()

    output_root = (study_root / "output").resolve()

    report_path = (output_root / "report.json").resolve()

    # --------------------------------------------------------
    # Security:
    # Make sure the resolved report path remains inside
    # the requested study directory.
    # --------------------------------------------------------

    if study_root not in report_path.parents:

        return error(
            "Invalid report path.",
            400,
        )

    # --------------------------------------------------------
    # Study does not exist
    # --------------------------------------------------------

    if not study_root.exists():

        return error(
            "Study does not exist.",
            404,
        )

    # --------------------------------------------------------
    # Report does not exist
    #
    # This can happen when:
    #
    # - analysis has not been executed yet
    # - no tumor was detected
    # - MedGemma generation failed
    # - report persistence failed
    # --------------------------------------------------------

    if not report_path.exists():

        return (
            jsonify(
                {
                    "available": False,
                    "success": False,
                    "study_id": study_id,
                    "error": ("MedGemma report does not exist " "for this study."),
                }
            ),
            404,
        )

    # --------------------------------------------------------
    # Make sure it is actually a file
    # --------------------------------------------------------

    if not report_path.is_file():

        return error(
            "MedGemma report path is not a file.",
            500,
        )

    # --------------------------------------------------------
    # Read persisted report
    # --------------------------------------------------------

    try:

        with open(
            report_path,
            "r",
            encoding="utf-8",
        ) as file:

            report = json.load(file)

    except json.JSONDecodeError:

        return error(
            "MedGemma report JSON is invalid or corrupted.",
            500,
        )

    except OSError as exc:

        return error(
            ("Unable to read MedGemma report: " f"{exc}"),
            500,
        )

    # --------------------------------------------------------
    # Validate basic JSON structure
    # --------------------------------------------------------

    if not isinstance(
        report,
        dict,
    ):

        return error(
            "MedGemma report has an invalid structure.",
            500,
        )

    # --------------------------------------------------------
    # Successful response
    # --------------------------------------------------------

    return (
        jsonify(
            {
                "available": True,
                "success": True,
                "study_id": study_id,
                "report": report,
            }
        ),
        200,
    )


# ============================================================
# PDF REPORT API
# PHASE 6.25
# ============================================================
#
# Endpoint:
#
#   GET /api/analysis/pdf?study_id=<study_id>
#
# Generates the PDF from the already persisted report.json.
#
# IMPORTANT:
#
# - Does NOT call MedGemma.
# - Does NOT rerun segmentation.
# - Does NOT rerun classification.
# - Uses the validated/persisted report only.
#
# ============================================================


@unified_segmentation_bp.get("/analysis/pdf")
def download_pdf_report():

    # --------------------------------------------------------
    # Get study ID
    # --------------------------------------------------------

    study_id = request.args.get(
        "study_id",
        type=str,
    )

    if not study_id:

        return error(
            "study_id is required.",
            400,
        )

    study_id = study_id.strip()

    # --------------------------------------------------------
    # Validate study ID
    # --------------------------------------------------------

    if len(study_id) != 32 or any(
        character not in "0123456789abcdefABCDEF" for character in study_id
    ):

        return error(
            "Invalid study_id.",
            400,
        )

    # --------------------------------------------------------
    # Build paths
    # --------------------------------------------------------

    study_root = (STUDIES_ROOT / study_id).resolve()

    output_root = (study_root / "output").resolve()

    report_path = (output_root / "report.json").resolve()

    pdf_path = (output_root / "BrainTumor_VLM_Report.pdf").resolve()

    # --------------------------------------------------------
    # Security:
    # Keep both report and PDF inside study directory.
    # --------------------------------------------------------

    if study_root not in report_path.parents:

        return error(
            "Invalid report path.",
            400,
        )

    if study_root not in pdf_path.parents:

        return error(
            "Invalid PDF path.",
            400,
        )

    # --------------------------------------------------------
    # Study validation
    # --------------------------------------------------------

    if not study_root.exists():

        return error(
            "Study does not exist.",
            404,
        )

    # --------------------------------------------------------
    # Persisted report is required.
    # --------------------------------------------------------

    if not report_path.exists():

        return (
            jsonify(
                {
                    "success": False,
                    "study_id": study_id,
                    "error": ("MedGemma report does not exist " "for this study."),
                }
            ),
            404,
        )

    if not report_path.is_file():

        return error(
            "MedGemma report path is not a file.",
            500,
        )

    # --------------------------------------------------------
    # Generate PDF.
    # --------------------------------------------------------

    try:

        generated_pdf = pdf_service().generate(
            report_json_path=report_path,
            output_pdf_path=pdf_path,
            study_id=study_id,
        )

    except Exception as exc:

        print("\n" + "=" * 70)
        print("PDF GENERATION ERROR")
        print("=" * 70)

        print(
            type(exc).__name__,
            ":",
            str(exc),
        )

        print("=" * 70)

        return error(
            f"PDF generation failed: {exc}",
            500,
        )

    # --------------------------------------------------------
    # Verify generated PDF.
    # --------------------------------------------------------

    if not generated_pdf.exists():

        return error(
            "PDF generation completed but file was not created.",
            500,
        )

    if not generated_pdf.is_file():

        return error(
            "Generated PDF path is not a file.",
            500,
        )

    if generated_pdf.stat().st_size <= 0:

        return error(
            "Generated PDF is empty.",
            500,
        )

    # --------------------------------------------------------
    # Send PDF to browser.
    # --------------------------------------------------------

    return send_file(
        str(generated_pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=(f"BrainTumor_VLM_Report_{study_id}.pdf"),
        max_age=0,
    )


# ============================================================
# ANALYSIS OUTPUT / IMAGE SERVING
# ============================================================
#
# The frontend may send:
#
#   visualizations/original_mri.png
#
# OR:
#
#   visualizations/mri_slices/slice_000.png
#
# The second form is used by:
#
#   PHASE 6.26 — MRI Slice Appendix
#
# Only explicitly supported generated images are served.
#
# ============================================================


@unified_segmentation_bp.get("/analysis/output")
def analysis_output():

    study_id = request.args.get(
        "study_id",
        type=str,
    )

    path_value = request.args.get(
        "path",
        type=str,
    )

    if not study_id:

        return error(
            "study_id is required.",
            400,
        )

    if not path_value:

        return error(
            "path is required.",
            400,
        )

    # --------------------------------------------------------
    # Validate study ID.
    # --------------------------------------------------------

    study_id = study_id.strip()

    if len(study_id) != 32 or any(
        character not in "0123456789abcdefABCDEF" for character in study_id
    ):

        return error(
            "Invalid study_id.",
            400,
        )

    # --------------------------------------------------------
    # Build paths.
    # --------------------------------------------------------

    study_root = (STUDIES_ROOT / study_id).resolve()

    output_root = (study_root / "output").resolve()

    visualization_root = (output_root / "visualizations").resolve()

    if not study_root.exists():

        return error(
            "Study does not exist.",
            404,
        )

    if not output_root.exists():

        return error(
            "Study output directory does not exist.",
            404,
        )

    if not visualization_root.exists():

        return error(
            "Visualization directory does not exist.",
            404,
        )

    # --------------------------------------------------------
    # Normalize requested path.
    #
    # Convert Windows separators to normal URL-style
    # separators before validation.
    # --------------------------------------------------------

    normalized_path = path_value.replace(
        "\\",
        "/",
    ).lstrip("/")

    # ========================================================
    # PHASE 6.26 — MRI SLICE PATH
    # ========================================================
    #
    # Valid examples:
    #
    #   visualizations/mri_slices/slice_000.png
    #   visualizations/mri_slices/slice_001.png
    #   visualizations/mri_slices/slice_154.png
    #
    # Only exactly three numeric digits are accepted.
    #
    # This prevents arbitrary file access.
    # ========================================================

    mri_slice_match = re.fullmatch(
        r"visualizations/mri_slices/slice_\d{3}\.png",
        normalized_path,
    )

    if mri_slice_match:

        candidate = (output_root / normalized_path).resolve()

        # ----------------------------------------------------
        # Security:
        # Candidate must remain inside output directory.
        # ----------------------------------------------------

        if output_root not in candidate.parents:

            return error(
                "Invalid MRI slice path.",
                400,
            )

        # ----------------------------------------------------
        # Verify requested slice exists.
        # ----------------------------------------------------

        if not candidate.exists():

            return error(
                "Requested MRI slice was not found.",
                404,
            )

        if not candidate.is_file():

            return error(
                "Requested MRI slice path is not a file.",
                404,
            )

        # ----------------------------------------------------
        # Serve MRI slice.
        # ----------------------------------------------------

        return send_file(
            str(candidate),
            mimetype="image/png",
            max_age=0,
        )

    # ========================================================
    # EXISTING VISUALIZATION HANDLING
    # ========================================================

    allowed_visualizations = {
        "original_mri.png",
        "tumor_mask.png",
        "segmentation_overlay.png",
        # Grad-CAM
        "gradcam_heatmap.png",
        "gradcam_overlay.png",
        "gradcam_tumor_focused_heatmap.png",
        "gradcam_tumor_focused_overlay.png",
    }

    # --------------------------------------------------------
    # Extract only the filename.
    #
    # Existing behavior is preserved here.
    # --------------------------------------------------------

    requested_name = Path(normalized_path).name

    # --------------------------------------------------------
    # Security:
    # Only explicitly generated visualization files
    # are allowed.
    # --------------------------------------------------------

    if requested_name not in allowed_visualizations:

        return error(
            "Requested visualization is not allowed.",
            400,
        )

    candidate = (visualization_root / requested_name).resolve()

    # --------------------------------------------------------
    # Security:
    # Never allow the requested path to escape the
    # visualization directory.
    # --------------------------------------------------------

    if visualization_root not in candidate.parents:

        return error(
            "Invalid visualization path.",
            400,
        )

    # --------------------------------------------------------
    # Verify the requested file actually exists.
    # --------------------------------------------------------

    if not candidate.exists():

        print("\n" + "=" * 70)
        print("ANALYSIS OUTPUT IMAGE NOT FOUND")
        print("=" * 70)

        print(
            "Study ID:",
            study_id,
        )

        print(
            "Requested path:",
            path_value,
        )

        print(
            "Expected file:",
            candidate,
        )

        print("\nAvailable visualization files:")

        for file in visualization_root.iterdir():

            if file.is_file():

                print(
                    " -",
                    file.name,
                )

        print("=" * 70)

        return error(
            "Requested output image was not found.",
            404,
        )

    # --------------------------------------------------------
    # Serve the EXACT requested visualization.
    # --------------------------------------------------------

    return send_file(
        str(candidate),
        mimetype="image/png",
        max_age=0,
    )
