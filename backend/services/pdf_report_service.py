from __future__ import annotations

import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)


class PDFReportService:
    """
    Generates the academic BrainTumor-VLM PDF report.

    Important:
    - Uses the persisted report.json.
    - Does NOT call MedGemma.
    - Does NOT rerun segmentation/classification.
    - Does NOT generate new clinical findings.

    Appendices:
    - Appendix A: MRI Slice Gallery
    - Appendix B: AI Visualization Gallery
    """

    REPORT_FILENAME = "BrainTumor_VLM_Report.pdf"

    def __init__(self) -> None:
        self.styles = getSampleStyleSheet()
        self._build_styles()

    # =========================================================
    # STYLE DEFINITIONS
    # =========================================================

    def _build_styles(self) -> None:

        self.title_style = ParagraphStyle(
            "PDFTitle",
            parent=self.styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=6 * mm,
        )

        self.subtitle_style = ParagraphStyle(
            "PDFSubtitle",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            spaceAfter=8 * mm,
        )

        self.section_style = ParagraphStyle(
            "PDFSection",
            parent=self.styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            spaceBefore=5 * mm,
            spaceAfter=3 * mm,
        )

        self.body_style = ParagraphStyle(
            "PDFBody",
            parent=self.styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            spaceAfter=2.5 * mm,
        )

        self.small_style = ParagraphStyle(
            "PDFSmall",
            parent=self.styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
        )

        self.disclaimer_style = ParagraphStyle(
            "PDFDisclaimer",
            parent=self.styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            spaceAfter=2 * mm,
        )

        self.footer_style = ParagraphStyle(
            "PDFFooter",
            parent=self.styles["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9,
            alignment=TA_CENTER,
        )

        # -----------------------------------------------------
        # APPENDIX STYLES
        # -----------------------------------------------------

        self.appendix_title_style = ParagraphStyle(
            "PDFAppendixTitle",
            parent=self.styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            alignment=TA_CENTER,
            spaceAfter=3 * mm,
        )

        self.appendix_description_style = ParagraphStyle(
            "PDFAppendixDescription",
            parent=self.styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=6 * mm,
        )

        self.image_caption_style = ParagraphStyle(
            "PDFImageCaption",
            parent=self.styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9,
            alignment=TA_CENTER,
        )

        self.primary_caption_style = ParagraphStyle(
            "PDFPrimaryCaption",
            parent=self.styles["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9,
            alignment=TA_CENTER,
        )

    # =========================================================
    # TEXT HELPERS
    # =========================================================

    @staticmethod
    def _safe_text(value: Any) -> str:
        """
        Convert values into PDF-safe text.
        """

        if value is None:
            return ""

        text = str(value)

        replacements = {
            "²": "^2",
            "³": "^3",
            "–": "-",
            "—": "-",
            "−": "-",
            "“": '"',
            "”": '"',
            "‘": "'",
            "’": "'",
            "→": "->",
            "×": "x",
            "≤": "<=",
            "≥": ">=",
            "≈": "~",
            "\u00a0": " ",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return text

    @classmethod
    def _paragraph_text(cls, value: Any) -> str:
        return html.escape(cls._safe_text(value)).replace("\n", "<br/>")

    @classmethod
    def _clean_heading(cls, value: Any) -> str:
        text = cls._safe_text(value).strip()
        text = re.sub(r"\s+", " ", text)
        return text

    # =========================================================
    # REPORT EXTRACTION
    # =========================================================

    @staticmethod
    def _extract_actual_report(payload: dict[str, Any]) -> dict[str, Any]:

        report = payload.get("report")

        if isinstance(report, dict):
            return report

        return payload

    @staticmethod
    def _extract_metadata(payload: dict[str, Any]) -> dict[str, Any]:

        metadata = payload.get("metadata")

        if isinstance(metadata, dict):
            return metadata

        return {}

    @staticmethod
    def _get_section(
        report: dict[str, Any],
        *names: str,
    ) -> Any:

        for name in names:

            if name in report:
                return report[name]

        return ""

    # =========================================================
    # LIST / DICT FORMATTERS
    # =========================================================

    @classmethod
    def _format_value(cls, value: Any) -> str:

        if value is None:
            return ""

        if isinstance(value, str):
            return value

        if isinstance(value, (int, float, bool)):
            return str(value)

        if isinstance(value, list):

            parts = []

            for item in value:

                if isinstance(item, dict):

                    parts.append("; ".join(f"{k}: {v}" for k, v in item.items()))

                else:
                    parts.append(str(item))

            return "\n".join(parts)

        if isinstance(value, dict):

            return "\n".join(
                f"{key}: {cls._format_value(val)}" for key, val in value.items()
            )

        return str(value)

    # =========================================================
    # SECTION BUILDER
    # =========================================================

    def _add_text_section(
        self,
        story: list,
        heading: str,
        content: Any,
    ) -> None:

        story.append(
            Paragraph(
                self._paragraph_text(heading),
                self.section_style,
            )
        )

        if isinstance(content, dict):

            for key, value in content.items():

                label = self._safe_text(str(key).replace("_", " ").title())

                formatted = self._format_value(value)

                story.append(
                    Paragraph(
                        f"<b>{html.escape(label)}:</b> "
                        f"{self._paragraph_text(formatted)}",
                        self.body_style,
                    )
                )

        elif isinstance(content, list):

            for item in content:

                formatted = self._format_value(item)

                story.append(
                    Paragraph(
                        self._paragraph_text(formatted),
                        self.body_style,
                    )
                )

        else:

            formatted = self._format_value(content)

            if formatted.strip():

                story.append(
                    Paragraph(
                        self._paragraph_text(formatted),
                        self.body_style,
                    )
                )

            else:

                story.append(
                    Paragraph(
                        "No information available.",
                        self.body_style,
                    )
                )

    # =========================================================
    # INFORMATION TABLE
    # =========================================================

    def _build_information_table(
        self,
        metadata: dict[str, Any],
        study_id: str,
    ) -> Table:

        report_date = (
            metadata.get("report_date")
            or metadata.get("analysis_date")
            or metadata.get("created_at")
        )

        if not report_date:

            report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        original_filename = (
            metadata.get("original_filename")
            or metadata.get("mri_file")
            or metadata.get("filename")
            or "patient.zip"
        )

        data = [
            [
                Paragraph(
                    "<b>MRI File</b>",
                    self.body_style,
                ),
                Paragraph(
                    self._paragraph_text(original_filename),
                    self.body_style,
                ),
            ],
            [
                Paragraph(
                    "<b>Analysis Date</b>",
                    self.body_style,
                ),
                Paragraph(
                    self._paragraph_text(report_date),
                    self.body_style,
                ),
            ],
            [
                Paragraph(
                    "<b>Study ID</b>",
                    self.body_style,
                ),
                Paragraph(
                    self._paragraph_text(study_id),
                    self.small_style,
                ),
            ],
        ]

        table = Table(
            data,
            colWidths=[42 * mm, 125 * mm],
            hAlign="LEFT",
        )

        table.setStyle(
            TableStyle(
                [
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.5,
                        colors.grey,
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP",
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        5,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        5,
                    ),
                ]
            )
        )

        return table

    # =========================================================
    # IMAGE HELPER
    # =========================================================

    @staticmethod
    def _build_pdf_image(
        image_path: Path,
        max_width: float,
        max_height: float,
    ) -> Image | None:
        """
        Safely create a ReportLab image while preserving
        its original aspect ratio.
        """

        try:

            image_path = Path(image_path)

            if not image_path.exists():
                return None

            if not image_path.is_file():
                return None

            reader = ImageReader(str(image_path))

            image_width, image_height = reader.getSize()

            if image_width <= 0 or image_height <= 0:
                return None

            scale = min(
                max_width / float(image_width),
                max_height / float(image_height),
            )

            draw_width = image_width * scale
            draw_height = image_height * scale

            image = Image(
                str(image_path),
                width=draw_width,
                height=draw_height,
            )

            image.hAlign = "CENTER"

            return image

        except Exception:

            return None

    # =========================================================
    # 6.26 - MRI SLICE APPENDIX
    # =========================================================

    def _build_mri_slice_appendix(
        self,
        story: list,
        report: dict[str, Any],
        report_json_path: Path,
    ) -> None:
        """
        Appendix A - MRI Slice Gallery.

        Reads all generated files from:

        output/
            visualizations/
                mri_slices/
                    slice_000.png
                    slice_001.png
                    ...
        """

        visual_root = Path(report_json_path).parent / "visualizations"

        mri_slice_root = visual_root / "mri_slices"

        # -----------------------------------------------------
        # Appendix heading
        # -----------------------------------------------------

        story.append(PageBreak())

        story.append(
            Paragraph(
                "Appendix A - MRI Slice Gallery",
                self.appendix_title_style,
            )
        )

        story.append(
            Paragraph(
                self._paragraph_text(
                    "Original preprocessed MRI slices used by "
                    "the AI analysis pipeline."
                ),
                self.appendix_description_style,
            )
        )

        # -----------------------------------------------------
        # Locate MRI slices
        # -----------------------------------------------------

        if not mri_slice_root.exists():

            story.append(
                Paragraph(
                    "No MRI slice images were available.",
                    self.body_style,
                )
            )

            return

        slice_paths = []

        for path in mri_slice_root.glob("slice_*.png"):

            if not path.is_file():
                continue

            match = re.fullmatch(
                r"slice_(\d+)\.png",
                path.name,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            try:

                index = int(match.group(1))

            except ValueError:

                continue

            slice_paths.append(
                (
                    index,
                    path,
                )
            )

        slice_paths.sort(key=lambda item: item[0])

        if not slice_paths:

            story.append(
                Paragraph(
                    "No MRI slice images were available.",
                    self.body_style,
                )
            )

            return

        # -----------------------------------------------------
        # Determine primary slice
        # -----------------------------------------------------

        quantitative = self._get_section(
            report,
            "quantitative_analysis",
            "Quantitative Lesion Assessment",
        )

        primary_slice_index = None

        if isinstance(
            quantitative,
            dict,
        ):

            primary_slice_index = quantitative.get("primary_slice_index")

        try:

            if primary_slice_index is not None:

                primary_slice_index = int(primary_slice_index)

        except (
            TypeError,
            ValueError,
        ):

            primary_slice_index = None

        # -----------------------------------------------------
        # Gallery configuration
        # -----------------------------------------------------

        columns = 3

        # Nine images per PDF page.
        # This keeps the gallery compact while avoiding
        # oversized table rows.
        cells_per_page = 9

        max_image_width = 48 * mm
        max_image_height = 43 * mm

        column_width = 55 * mm

        # -----------------------------------------------------
        # Process pages
        # -----------------------------------------------------

        for start in range(
            0,
            len(slice_paths),
            cells_per_page,
        ):

            chunk = slice_paths[start : start + cells_per_page]

            rows = []
            current_row = []

            for index, image_path in chunk:

                image = self._build_pdf_image(
                    image_path,
                    max_image_width,
                    max_image_height,
                )

                # Skip invalid image safely.
                if image is None:
                    continue

                is_primary = (
                    primary_slice_index is not None and index == primary_slice_index
                )

                if is_primary:

                    caption_style = self.primary_caption_style

                    caption_text = f"Slice {index} - PRIMARY SLICE"

                else:

                    caption_style = self.image_caption_style

                    caption_text = f"Slice {index}"

                # IMPORTANT:
                # Do NOT wrap this in KeepTogether.
                # KeepTogether + Image inside Table cells
                # can cause ReportLab LayoutError.
                cell = [
                    image,
                    Spacer(
                        1,
                        1.5 * mm,
                    ),
                    Paragraph(
                        self._paragraph_text(caption_text),
                        caption_style,
                    ),
                ]

                current_row.append(cell)

                if len(current_row) == columns:

                    rows.append(current_row)

                    current_row = []

            # -------------------------------------------------
            # Handle incomplete final row
            # -------------------------------------------------

            if current_row:

                while len(current_row) < columns:

                    current_row.append("")

                rows.append(current_row)

            if not rows:
                continue

            gallery_table = Table(
                rows,
                colWidths=[column_width for _ in range(columns)],
                hAlign="CENTER",
            )

            gallery_table.setStyle(
                TableStyle(
                    [
                        (
                            "VALIGN",
                            (0, 0),
                            (-1, -1),
                            "MIDDLE",
                        ),
                        (
                            "ALIGN",
                            (0, 0),
                            (-1, -1),
                            "CENTER",
                        ),
                        (
                            "LEFTPADDING",
                            (0, 0),
                            (-1, -1),
                            2,
                        ),
                        (
                            "RIGHTPADDING",
                            (0, 0),
                            (-1, -1),
                            2,
                        ),
                        (
                            "TOPPADDING",
                            (0, 0),
                            (-1, -1),
                            3,
                        ),
                        (
                            "BOTTOMPADDING",
                            (0, 0),
                            (-1, -1),
                            4,
                        ),
                    ]
                )
            )

            story.append(gallery_table)

            # -------------------------------------------------
            # New PDF page if more MRI slices remain
            # -------------------------------------------------

            if start + cells_per_page < len(slice_paths):

                story.append(PageBreak())

    # =========================================================
    # 6.27 - AI VISUALIZATION APPENDIX
    # =========================================================

    def _build_ai_visualization_appendix(
        self,
        story: list,
        report_json_path: Path,
    ) -> None:
        """
        Appendix B - AI Visualization Gallery.

        Uses already-generated visualization files.

        No AI model is rerun.
        """

        visual_root = Path(report_json_path).parent / "visualizations"

        story.append(PageBreak())

        story.append(
            Paragraph(
                "Appendix B - AI Visualization Gallery",
                self.appendix_title_style,
            )
        )

        story.append(
            Paragraph(
                self._paragraph_text(
                    "AI-generated segmentation and explainability "
                    "visualizations produced during the analysis pipeline."
                ),
                self.appendix_description_style,
            )
        )

        # -----------------------------------------------------
        # Existing AI visualization files
        # -----------------------------------------------------

        visualization_items = [
            (
                "tumor_mask.png",
                "Tumor Mask",
            ),
            (
                "segmentation_overlay.png",
                "Segmentation Overlay",
            ),
            (
                "gradcam_heatmap.png",
                "Grad-CAM Heatmap",
            ),
            (
                "gradcam_overlay.png",
                "Grad-CAM Overlay",
            ),
            (
                "gradcam_tumor_focused_heatmap.png",
                "Tumor-Focused Grad-CAM Heatmap",
            ),
            (
                "gradcam_tumor_focused_overlay.png",
                "Tumor-Focused Grad-CAM Overlay",
            ),
        ]

        available_items = []

        for filename, label in visualization_items:

            image_path = visual_root / filename

            if not image_path.exists():
                continue

            if not image_path.is_file():
                continue

            available_items.append(
                (
                    image_path,
                    label,
                )
            )

        if not available_items:

            story.append(
                Paragraph(
                    "No AI visualization images were available.",
                    self.body_style,
                )
            )

            return

        # -----------------------------------------------------
        # Two-column visualization gallery
        # -----------------------------------------------------

        columns = 2

        max_image_width = 72 * mm
        max_image_height = 52 * mm

        column_width = 82 * mm

        rows = []
        current_row = []

        for image_path, label in available_items:

            image = self._build_pdf_image(
                image_path,
                max_image_width,
                max_image_height,
            )

            if image is None:
                continue

            # IMPORTANT:
            # No KeepTogether here either.
            cell = [
                image,
                Spacer(
                    1,
                    2 * mm,
                ),
                Paragraph(
                    self._paragraph_text(label),
                    self.image_caption_style,
                ),
            ]

            current_row.append(cell)

            if len(current_row) == columns:

                rows.append(current_row)

                current_row = []

        if current_row:

            while len(current_row) < columns:

                current_row.append("")

            rows.append(current_row)

        if not rows:

            story.append(
                Paragraph(
                    "No valid AI visualization images were available.",
                    self.body_style,
                )
            )

            return

        gallery_table = Table(
            rows,
            colWidths=[column_width for _ in range(columns)],
            hAlign="CENTER",
        )

        gallery_table.setStyle(
            TableStyle(
                [
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "MIDDLE",
                    ),
                    (
                        "ALIGN",
                        (0, 0),
                        (-1, -1),
                        "CENTER",
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        5,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                ]
            )
        )

        story.append(gallery_table)

    # =========================================================
    # PAGE FOOTER
    # =========================================================

    @staticmethod
    def _draw_footer(canvas, doc) -> None:

        canvas.saveState()

        width, _ = A4

        canvas.setFont(
            "Helvetica",
            7,
        )

        canvas.drawCentredString(
            width / 2,
            10 * mm,
            ("BrainTumor-VLM | Academic Demonstration | " f"Page {doc.page}"),
        )

        canvas.restoreState()

    # =========================================================
    # MAIN GENERATION
    # =========================================================

    def generate(
        self,
        report_json_path: Path,
        output_pdf_path: Path,
        study_id: str,
    ) -> Path:

        report_json_path = Path(report_json_path)

        output_pdf_path = Path(output_pdf_path)

        if not report_json_path.exists():

            raise FileNotFoundError(
                f"Persisted report not found: " f"{report_json_path}"
            )

        with report_json_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            payload = json.load(file)

        if not isinstance(payload, dict):

            raise ValueError("Persisted report.json must contain " "a JSON object.")

        report = self._extract_actual_report(payload)

        metadata = self._extract_metadata(payload)

        output_pdf_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        document = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title="Brain MRI Examination Report",
            author="BrainTumor-VLM",
        )

        story: list = []

        # =====================================================
        # HEADER
        # =====================================================

        story.append(
            Paragraph(
                "Brain MRI Examination Report",
                self.title_style,
            )
        )

        story.append(
            Paragraph(
                "BrainTumor-VLM | " "Automated AI-assisted analysis",
                self.subtitle_style,
            )
        )

        # =====================================================
        # PATIENT / SCAN INFORMATION
        # =====================================================

        story.append(
            Paragraph(
                "Examination Information",
                self.section_style,
            )
        )

        story.append(
            self._build_information_table(
                metadata,
                study_id,
            )
        )

        story.append(
            Spacer(
                1,
                3 * mm,
            )
        )

        # =====================================================
        # FINDINGS
        # =====================================================

        findings = self._get_section(
            report,
            "findings",
            "Findings",
        )

        self._add_text_section(
            story,
            "Findings",
            findings,
        )

        # =====================================================
        # AI-ASSISTED IMPRESSION
        # =====================================================

        impression = self._get_section(
            report,
            "ai_assisted_impression",
            "Radiological Impression",
            "clinical_impression",
        )

        self._add_text_section(
            story,
            "Radiological Impression",
            impression,
        )

        # =====================================================
        # QUANTITATIVE ANALYSIS
        # =====================================================

        quantitative = self._get_section(
            report,
            "quantitative_analysis",
            "Quantitative Lesion Assessment",
        )

        self._add_text_section(
            story,
            "Quantitative Lesion Assessment",
            quantitative,
        )

        # =====================================================
        # LIMITATIONS
        # =====================================================

        limitations = self._get_section(
            report,
            "limitations",
            "Limitations",
        )

        self._add_text_section(
            story,
            "Limitations",
            limitations,
        )

        # =====================================================
        # DISCLAIMER
        # =====================================================

        story.append(
            Spacer(
                1,
                5 * mm,
            )
        )

        disclaimer_table = Table(
            [
                [
                    Paragraph(
                        "<b>Research / Academic Demonstration</b>",
                        self.disclaimer_style,
                    )
                ],
                [
                    Paragraph(
                        self._paragraph_text(
                            "This system is intended for academic "
                            "research and demonstration purposes and "
                            "is not a substitute for professional "
                            "medical diagnosis."
                        ),
                        self.disclaimer_style,
                    )
                ],
            ],
            colWidths=[167 * mm],
        )

        disclaimer_table.setStyle(
            TableStyle(
                [
                    (
                        "BOX",
                        (0, 0),
                        (-1, -1),
                        0.8,
                        colors.grey,
                    ),
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.whitesmoke,
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                ]
            )
        )

        story.append(disclaimer_table)

        # =====================================================
        # 6.26 - MRI SLICE APPENDIX
        # =====================================================

        self._build_mri_slice_appendix(
            story,
            report,
            report_json_path,
        )

        # =====================================================
        # 6.27 - AI VISUALIZATION APPENDIX
        # =====================================================

        self._build_ai_visualization_appendix(
            story,
            report_json_path,
        )

        # =====================================================
        # BUILD PDF
        # =====================================================

        document.build(
            story,
            onFirstPage=self._draw_footer,
            onLaterPages=self._draw_footer,
        )

        # =====================================================
        # FINAL VALIDATION
        # =====================================================

        if not output_pdf_path.exists():

            raise RuntimeError(
                "PDF generation completed but " "output file was not created."
            )

        if output_pdf_path.stat().st_size <= 0:

            raise RuntimeError("Generated PDF file is empty.")

        return output_pdf_path
