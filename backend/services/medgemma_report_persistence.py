"""
MedGemma Report Persistence

Phase 6.20

Persists a validated MedGemma Brain MRI report
inside the study output directory.

This service:
- saves validated reports
- loads persisted reports
- prevents persistence of invalid reports
- does not modify result.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class MedGemmaReportPersistence:

    REPORT_FILENAME = "report.json"

    # --------------------------------------------------------------
    # Path handling
    # --------------------------------------------------------------

    @classmethod
    def get_report_path(
        cls,
        output_directory: str | Path,
    ) -> Path:

        output_directory = Path(output_directory)

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        return output_directory / cls.REPORT_FILENAME

    # --------------------------------------------------------------
    # Persistence
    # --------------------------------------------------------------

    @classmethod
    def save_report(
        cls,
        report: Dict[str, Any],
        output_directory: str | Path,
        validation_result: Dict[str, Any] | None = None,
    ) -> Path:

        if not isinstance(report, dict):
            raise ValueError("report must be a dictionary.")

        if not report:
            raise ValueError("report cannot be empty.")

        if validation_result is not None:

            if not isinstance(
                validation_result,
                dict,
            ):
                raise ValueError("validation_result must be " "a dictionary.")

            if validation_result.get("valid") is not True:

                raise ValueError("Cannot persist an invalid report.")

        report_path = cls.get_report_path(output_directory)

        persisted_data = {
            "report": report,
            "schema_version": report.get(
                "schema_version",
                "1.0",
            ),
            "validation": (
                validation_result
                if validation_result is not None
                else {
                    "valid": True,
                    "status": "validated",
                }
            ),
            "metadata": {
                "report_type": report.get(
                    "report_type",
                    "AI-Assisted Brain MRI Analysis Report",
                ),
                "persisted_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        temporary_path = report_path.with_suffix(".tmp")

        try:

            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    persisted_data,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            temporary_path.replace(report_path)

        except Exception:

            if temporary_path.exists():
                temporary_path.unlink()

            raise

        return report_path

    # --------------------------------------------------------------
    # Loading
    # --------------------------------------------------------------

    @classmethod
    def load_report(
        cls,
        output_directory: str | Path,
    ) -> Dict[str, Any]:

        report_path = cls.get_report_path(output_directory)

        if not report_path.exists():

            raise FileNotFoundError(f"Persisted report not found: " f"{report_path}")

        with report_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        if not isinstance(
            data,
            dict,
        ):

            raise ValueError("Persisted report file must " "contain a JSON object.")

        if "report" not in data:

            raise ValueError("Persisted report is missing " "the 'report' field.")

        return data

    # --------------------------------------------------------------
    # Convenience loader
    # --------------------------------------------------------------

    @classmethod
    def load_report_content(
        cls,
        output_directory: str | Path,
    ) -> Dict[str, Any]:

        data = cls.load_report(output_directory)

        report = data.get("report")

        if not isinstance(
            report,
            dict,
        ):

            raise ValueError("Persisted report content " "is invalid.")

        return report
