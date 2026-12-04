/* ============================================================
   BRAIN TUMOR VLM — CLINICAL REPORT PAGE
   ============================================================ */

/* ============================================================
   COMMON HELPERS
   ============================================================ */

function setText(id, value) {
  const element = document.getElementById(id);

  if (!element) {
    return;
  }

  element.textContent =
    value !== undefined && value !== null && value !== "" ? value : "-";
}

function setButtonText(button, text) {
  if (!button) return;
  const span = button.querySelector("span");
  if (span) span.textContent = text;
  else button.textContent = text;
}

function getButtonText(button) {
  if (!button) return "";
  const span = button.querySelector("span");
  return span ? span.textContent : button.textContent;
}

/* ============================================================
   TUMOR CLASS LABEL
   ============================================================ */

function formatTumorClass(value) {
  if (!value) {
    return "-";
  }

  const normalized = String(value).trim().toUpperCase();

  /*
   * IMPORTANT:
   *
   * GLI is the model's Glioma category.
   * Do NOT expand GLI to Glioblastoma.
   */

  if (normalized === "GLI") {
    return "Glioma (GLI)";
  }

  if (normalized === "MEN") {
    return "Meningioma (MEN)";
  }

  if (normalized === "PIT") {
    return "Pituitary Tumor (PIT)";
  }

  return String(value);
}

/* ============================================================
   SAFE TEXT NORMALIZATION
   ============================================================ */

function normalizeReportText(text) {
  if (!text) {
    return "";
  }

  let normalized = String(text);

  /*
   * Prevent the incorrect automatic expansion
   * of the GLI model category to Glioblastoma.
   */

  normalized = normalized.replace(
    /Glioblastoma\s*\(\s*GLI\s*\)/gi,
    "Glioma (GLI)",
  );

  normalized = normalized.replace(
    /Glioblastoma\s+category/gi,
    "Glioma category",
  );

  normalized = normalized.replace(
    /glioblastoma\s*\(\s*gli\s*\)/gi,
    "Glioma (GLI)",
  );

  return normalized;
}

/* ============================================================
   GET STUDY ID
   ============================================================ */

function getStudyId() {
  const studyId = sessionStorage.getItem("studyId");

  if (!studyId) {
    console.warn("No studyId found in sessionStorage.");

    return null;
  }

  return studyId;
}

/* ============================================================
   LOAD MRI INFORMATION
   ============================================================ */

function loadMRIInformation() {
  const storedUpload = sessionStorage.getItem("mriUploadResult");

  if (!storedUpload) {
    console.warn("No mriUploadResult found in sessionStorage.");

    return;
  }

  try {
    const data = JSON.parse(storedUpload);

    const fileName = data.file?.original_name || "Patient MRI ZIP";
    setText("reportFile", fileName);
    setText("reportInfoFile", fileName);

    const uploadedAt = data.file?.uploaded_at || data.uploaded_at;
    if (uploadedAt) {
      try {
        const d = new Date(uploadedAt);
        if (!Number.isNaN(d.getTime())) {
          const formatted = d.toLocaleString();
          setText("reportInfoDate", formatted);
        }
      } catch (_) {}
    }

    const study = data.study || {};
    const modalities = study.modalities || {};
    const first =
      modalities.t1n ||
      modalities.t1c ||
      modalities.t2w ||
      modalities.t2f ||
      modalities.pit_t1w;

    if (first) {
      if (Array.isArray(first.shape)) {
        setText("reportInfoShape", first.shape.join(" × "));
      }
      if (Array.isArray(first.voxel_sizes)) {
        setText("reportInfoVoxel", first.voxel_sizes.join(" × ") + " mm");
      }
    }
  } catch (error) {
    console.error("Unable to load MRI upload information:", error);
  }
}

/* ============================================================
   FETCH MEDGEMMA REPORT
   ============================================================ */

async function fetchMedGemmaReport(studyId) {
  if (!studyId) {
    throw new Error("Study ID is missing.");
  }

  const url = `/api/analysis/report?study_id=${encodeURIComponent(studyId)}`;

  console.log("Fetching MedGemma clinical report:", url);

  const response = await fetch(url, {
    method: "GET",
    cache: "no-store",
  });

  if (!response.ok) {
    if (response.status === 404) {
      throw new Error("MedGemma report is not available for this study.");
    }

    throw new Error(`Unable to retrieve clinical report (${response.status}).`);
  }

  const data = await response.json();

  console.log("MedGemma clinical report API response:", data);

  if (!data || data.available !== true || !data.report) {
    throw new Error("MedGemma report is unavailable.");
  }

  return data;
}

/* ============================================================
   RENDER REPORT DATE
   ============================================================ */

function formatDisplayDate(rawValue) {
  if (!rawValue) return null;
  try {
    const d = new Date(rawValue);
    if (Number.isNaN(d.getTime())) {
      return String(rawValue);
    }
    return d.toLocaleString();
  } catch (_) {
    return String(rawValue);
  }
}

function resolveReportDate(apiData) {
  const persistedReport = apiData?.report || {};
  const metadata = persistedReport.metadata || {};

  /* 1. MedGemma report persisted timestamp (most accurate). */
  if (metadata.persisted_at) {
    return { source: "metadata", value: metadata.persisted_at };
  }

  /* 2. Top-level metadata inside persistedReport (fallback). */
  const topMeta = persistedReport.meta || persistedReport.generated_at || null;
  if (topMeta) {
    return { source: "report", value: topMeta };
  }

  /* 3. Cached analysis date from the analysis-complete event. */
  const cached = sessionStorage.getItem("analysisDate");
  if (cached) {
    return { source: "session", value: cached };
  }

  /* 4. MRI upload timestamp (safe fallback). */
  try {
    const storedUpload = sessionStorage.getItem("mriUploadResult");
    if (storedUpload) {
      const data = JSON.parse(storedUpload);
      const uploadAt =
        data?.file?.uploaded_at ||
        data?.uploaded_at ||
        data?.file?.timestamp ||
        data?.timestamp ||
        null;
      if (uploadAt) {
        return { source: "upload", value: uploadAt };
      }
    }
  } catch (_) {}

  return null;
}

function setAllReportDates(displayText) {
  setText("reportDate", displayText);
  setText("reportInfoDate", displayText);
}

function renderReportDate(apiData) {
  const resolved = resolveReportDate(apiData);

  if (!resolved) {
    console.warn("No report date could be resolved from API or session.");
    setAllReportDates("-");
    return;
  }

  const displayText = formatDisplayDate(resolved.value);

  if (!displayText) {
    setAllReportDates("-");
    return;
  }

  setAllReportDates(displayText);

  /* Persist the resolved date so refreshes and re-renders keep it. */
  if (resolved.source === "metadata" || resolved.source === "report") {
    try {
      sessionStorage.setItem("analysisDate", String(resolved.value));
    } catch (_) {}
  }

  console.log(`Report date resolved (${resolved.source}):`, resolved.value, "→", displayText);
}

/* ============================================================
   RENDER FINDINGS
   ============================================================ */

function renderFindings(report) {
  const element = document.getElementById("findings");

  if (!element) {
    return;
  }

  const findings = normalizeReportText(report.findings || "");

  element.textContent = findings || "No findings were generated.";
}

/* ============================================================
   RENDER AI-ASSISTED IMPRESSION
   ============================================================ */

function renderClinicalImpression(report) {
  const element = document.getElementById("clinicalImpression");

  if (!element) {
    return;
  }

  let impression = normalizeReportText(report.ai_assisted_impression || "");

  /*
   * If MedGemma omitted the impression,
   * construct a safe evidence-based fallback
   * from the validated classification.
   */

  if (!impression) {
    const quantitative = report.quantitative_analysis || {};

    const tumorType = formatTumorClass(quantitative.predicted_tumor_type);

    if (tumorType !== "-") {
      impression =
        `AI-assisted classification predicts ${tumorType}. ` +
        `This prediction requires clinical correlation.`;
    }
  }

  element.textContent =
    impression || "AI-assisted clinical impression is unavailable.";
}

/* ============================================================
   RENDER QUANTITATIVE ANALYSIS
   ============================================================ */

function renderQuantitativeAnalysis(report) {
  const element = document.getElementById("quantitativeAnalysis");

  if (!element) {
    return;
  }

  const quantitative = report.quantitative_analysis || {};

  const parts = [];

  /* --------------------------------------------------------
       Tumor category
       -------------------------------------------------------- */

  if (
    quantitative.predicted_tumor_type !== undefined &&
    quantitative.predicted_tumor_type !== null
  ) {
    parts.push(
      `Predicted tumor category: ` +
        `${formatTumorClass(quantitative.predicted_tumor_type)}`,
    );
  }


  /* --------------------------------------------------------
       Tumor area
       -------------------------------------------------------- */

  if (
    quantitative.tumor_area_mm2 !== undefined &&
    quantitative.tumor_area_mm2 !== null
  ) {
    parts.push(
      `Tumor area: ` + `${Number(quantitative.tumor_area_mm2).toFixed(2)} mm²`,
    );
  }

  /* --------------------------------------------------------
       Tumor area percentage
       -------------------------------------------------------- */

  if (
    quantitative.tumor_area_percent !== undefined &&
    quantitative.tumor_area_percent !== null
  ) {
    parts.push(
      `Tumor area percentage: ` +
        `${Number(quantitative.tumor_area_percent).toFixed(2)}%`,
    );
  }

  /* --------------------------------------------------------
       Approximate slice volume
       -------------------------------------------------------- */

  if (
    quantitative.approximate_slice_volume_cm3 !== undefined &&
    quantitative.approximate_slice_volume_cm3 !== null
  ) {
    parts.push(
      `Approximate slice volume: ` +
        `${Number(quantitative.approximate_slice_volume_cm3).toFixed(3)} cm³`,
    );
  }

  /* --------------------------------------------------------
       Approximate location
       -------------------------------------------------------- */

  if (quantitative.approximate_location) {
    parts.push(
      `Approximate location: ` + `${quantitative.approximate_location}`,
    );
  }

  /* --------------------------------------------------------
       Tumor-containing slices
       -------------------------------------------------------- */

  if (
    quantitative.predicted_tumor_slices !== undefined &&
    quantitative.predicted_tumor_slices !== null &&
    quantitative.total_slices !== undefined &&
    quantitative.total_slices !== null
  ) {
    parts.push(
      `Tumor-containing slices: ` +
        `${quantitative.predicted_tumor_slices} ` +
        `of ${quantitative.total_slices}`,
    );
  }

  /* --------------------------------------------------------
       Primary slice
       -------------------------------------------------------- */

  if (
    quantitative.primary_slice_index !== undefined &&
    quantitative.primary_slice_index !== null
  ) {
    parts.push(`Primary slice index: ` + `${quantitative.primary_slice_index}`);
  }

  /* --------------------------------------------------------
       Render
       -------------------------------------------------------- */

  element.textContent =
    parts.length > 0
      ? parts.join(". ") + "."
      : "Quantitative analysis is unavailable.";
}


/* ============================================================
   RENDER LIMITATIONS
   ============================================================ */

function renderLimitations(report) {
  const element = document.getElementById("limitations");

  if (!element) {
    return;
  }

  const limitations = normalizeReportText(report.limitations || "");

  element.textContent =
    limitations ||
    "This is an AI-assisted academic analysis and does not replace professional medical diagnosis.";
}

/* ============================================================
   PHASE 6.26 — MRI SLICE GALLERY
   ============================================================ */

function renderMRISliceGallery(report) {
  const gallery = document.getElementById("mriSliceGallery");

  const status = document.getElementById("mriSliceStatus");

  if (!gallery || !status) {
    return;
  }

  const quantitative = report.quantitative_analysis || {};

  const totalSlices = Number(quantitative.total_slices);

  const primarySliceIndex =
    quantitative.primary_slice_index !== undefined &&
    quantitative.primary_slice_index !== null
      ? Number(quantitative.primary_slice_index)
      : null;

  if (!Number.isFinite(totalSlices) || totalSlices <= 0) {
    status.textContent = "MRI slice information is unavailable.";

    gallery.innerHTML = `
      <div class="mri-slice-error">
        The report does not contain a valid MRI slice count.
      </div>
    `;

    return;
  }

  /*
   * The backend saves slices using zero-based filenames:
   *
   * slice_000.png
   * slice_001.png
   * ...
   *
   * Therefore we generate exactly totalSlices images.
   */

  gallery.innerHTML = "";

  status.textContent = `Showing all ${totalSlices} preprocessed MRI slices used by the AI pipeline.`;

  for (let index = 0; index < totalSlices; index += 1) {
    const card = document.createElement("div");

    card.className = "mri-slice-card";

    if (primarySliceIndex !== null && index === primarySliceIndex) {
      card.classList.add("primary-slice");
    }

    const imageWrapper = document.createElement("div");

    imageWrapper.className = "mri-slice-image-wrapper";

    const image = document.createElement("img");

    image.className = "mri-slice-image";

    image.alt = `MRI slice ${index + 1}`;

    /*
     * Lazy loading prevents the browser from loading
     * every image simultaneously.
     */

    image.loading = "lazy";

    image.decoding = "async";

    const sliceName = `slice_${String(index).padStart(3, "0")}.png`;

    const imageUrl = `/api/analysis/output?study_id=${encodeURIComponent(
      getStudyId(),
    )}&path=${encodeURIComponent(`visualizations/mri_slices/${sliceName}`)}`;

    image.src = imageUrl;

    image.addEventListener("error", function () {
      imageWrapper.innerHTML = "";

      const errorText = document.createElement("div");

      errorText.className = "mri-slice-error";

      errorText.textContent = "Unable to load this MRI slice.";

      imageWrapper.appendChild(errorText);
    });

    imageWrapper.appendChild(image);

    card.appendChild(imageWrapper);

    const label = document.createElement("div");

    label.className = "mri-slice-label";

    label.textContent = `Slice ${index + 1}`;

    card.appendChild(label);

    if (primarySliceIndex !== null && index === primarySliceIndex) {
      const badge = document.createElement("div");

      badge.className = "mri-primary-badge";

      badge.textContent = "Primary Slice";

      card.appendChild(badge);
    }

    gallery.appendChild(card);
  }

  console.log(`MRI Slice Appendix rendered: ${totalSlices} slices.`);
}

function renderAIVisualizationGallery(report) {
  const gallery = document.getElementById("aiVisualizationGallery");
  const status = document.getElementById("aiVisualizationStatus");

  if (!gallery || !status) return;

  const studyId = getStudyId();

  if (!studyId) {
    status.textContent = "AI visualization information is unavailable.";
    gallery.innerHTML = `<div class="ai-visualization-error">Study ID is unavailable.</div>`;
    return;
  }

  const visualizations = [
    {
      filename: "tumor_mask.png",
      title: "Tumor Mask",
      description:
        "Binary tumor segmentation mask generated by the U-Net model.",
    },
    {
      filename: "segmentation_overlay.png",
      title: "Segmentation Overlay",
      description: "MRI slice with the predicted tumor segmentation overlay.",
    },
    {
      filename: "gradcam_heatmap.png",
      title: "Grad-CAM Heatmap",
      description:
        "Grad-CAM visualization showing model attention for classification.",
    },
    {
      filename: "gradcam_overlay.png",
      title: "Grad-CAM Overlay",
      description: "Grad-CAM attention map overlaid on the MRI image.",
    },
    {
      filename: "gradcam_tumor_focused_heatmap.png",
      title: "Tumor-Focused Grad-CAM Heatmap",
      description: "Grad-CAM heatmap focused on the segmented tumor region.",
    },
    {
      filename: "gradcam_tumor_focused_overlay.png",
      title: "Tumor-Focused Grad-CAM Overlay",
      description:
        "Tumor-focused Grad-CAM visualization overlaid on the MRI image.",
    },
  ];

  gallery.innerHTML = "";
  status.textContent =
    "Showing AI-generated segmentation and explainability visualizations.";

  visualizations.forEach((visualization) => {
    const card = document.createElement("div");
    card.className = "ai-visualization-card";

    const imageWrapper = document.createElement("div");
    imageWrapper.className = "ai-visualization-image-wrapper";

    const image = document.createElement("img");
    image.className = "ai-visualization-image";
    image.alt = visualization.title;
    image.loading = "lazy";
    image.decoding = "async";

    const imageUrl =
      `/api/analysis/output?study_id=${encodeURIComponent(studyId)}` +
      `&path=${encodeURIComponent(visualization.filename)}`;

    image.src = imageUrl;

    image.addEventListener("error", () => {
      imageWrapper.innerHTML = `<div class="ai-visualization-error">Unable to load this visualization.</div>`;
    });

    imageWrapper.appendChild(image);
    card.appendChild(imageWrapper);

    const label = document.createElement("div");
    label.className = "ai-visualization-label";
    label.textContent = visualization.title;
    card.appendChild(label);

    const description = document.createElement("div");
    description.className = "ai-visualization-description";
    description.textContent = visualization.description;
    card.appendChild(description);

    gallery.appendChild(card);
  });
}

/* ============================================================
   RENDER COMPLETE REPORT
   ============================================================ */

function renderReport(apiData) {
  /*
   * API structure:
   *
   * apiData
   *   └── report
   *        ├── report
   *        │    ├── findings
   *        │    ├── ai_assisted_impression
   *        │    ├── quantitative_analysis
   *        │    ├── explainability
   *        │    └── limitations
   *        │
   *        ├── schema_version
   *        ├── validation
   *        └── metadata
   */

  const persistedReport = apiData.report || {};

  const report = persistedReport.report || {};

  console.log("Parsed MedGemma report:", report);

  renderReportDate(apiData);

  renderFindings(report);

  renderClinicalImpression(report);

  renderQuantitativeAnalysis(report);

  renderLimitations(report);

  /*
   * PHASE 6.26
   *
   * Render all original MRI slices after the
   * existing clinical report has been rendered.
   */

  renderMRISliceGallery(report);
  renderAIVisualizationGallery(report);
}

/* ============================================================
   ERROR DISPLAY
   ============================================================ */

function renderReportError(message) {
  console.error("Clinical report error:", message);

  setText("findings", "Unable to load the MedGemma findings.");

  setText(
    "clinicalImpression",
    "Unable to load the AI-assisted clinical impression.",
  );

  setText("quantitativeAnalysis", "Unable to load the quantitative analysis.");

  setText("limitations", message || "Unable to load the clinical report.");

  const status = document.getElementById("mriSliceStatus");

  const gallery = document.getElementById("mriSliceGallery");

  if (status) {
    status.textContent = "Unable to load MRI slices.";
  }

  if (gallery) {
    gallery.innerHTML = `
      <div class="mri-slice-error">
        ${message || "Unable to load the clinical report."}
      </div>
    `;
  }
}

/* ============================================================
   PDF BUTTON
   ============================================================ */

function initializePDFButton() {
  const button = document.getElementById("downloadPdfButton");

  if (!button) {
    return;
  }

  button.addEventListener("click", async function () {
    const studyId = getStudyId();

    if (!studyId) {
      alert(
        "Study ID is missing. Please return to the Results page and try again.",
      );

      return;
    }

    /*
     * ========================================================
     * PHASE 6.25 — PDF GENERATION
     * ========================================================
     *
     * The backend generates the PDF from the already
     * persisted report.json.
     *
     * No MedGemma generation is triggered here.
     * No segmentation/classification is rerun.
     * ========================================================
     */

    const url = `/api/analysis/pdf?study_id=${encodeURIComponent(studyId)}`;

    console.log("Requesting PDF clinical report:", url);

    const originalText = getButtonText(button);

    try {
      button.disabled = true;

      setButtonText(button, "Generating PDF...");

      const response = await fetch(url, {
        method: "GET",
        cache: "no-store",
      });

      if (!response.ok) {
        let message = `Unable to generate PDF report (${response.status}).`;

        /*
         * Try to read the backend error response.
         */

        try {
          const data = await response.json();

          if (data && data.message) {
            message = data.message;
          } else if (data && data.error) {
            message = data.error;
          }
        } catch (_) {
          /*
           * Response may not be JSON.
           * Keep the default error message.
           */
        }

        throw new Error(message);
      }

      /*
       * PDF response is binary data.
       */

      const blob = await response.blob();

      if (!blob || blob.size === 0) {
        throw new Error("Generated PDF is empty.");
      }

      /*
       * Create temporary browser download URL.
       */

      const downloadUrl = window.URL.createObjectURL(blob);

      const link = document.createElement("a");

      link.href = downloadUrl;

      link.download = `BrainTumor_VLM_Report_${studyId}.pdf`;

      document.body.appendChild(link);

      link.click();

      link.remove();

      /*
       * Release temporary object URL.
       */

      window.URL.revokeObjectURL(downloadUrl);

      console.log("Clinical PDF report downloaded successfully.");
    } catch (error) {
      console.error("PDF generation/download error:", error);

      alert(error.message || "Unable to generate the PDF report.");
    } finally {
      button.disabled = false;

      setButtonText(button, originalText);
    }
  });
}

/* ============================================================
   MAIN INITIALIZATION
   ============================================================ */

async function initializeReportPage() {
  console.log("================================================");

  console.log("BrainTumor-VLM Clinical Report Page");

  console.log("================================================");

  /*
   * Load existing MRI information.
   */

  loadMRIInformation();

  /*
   * Get study ID.
   */

  const studyId = getStudyId();

  if (!studyId) {
    renderReportError(
      "No MRI study was found. Please return to the Results page.",
    );

    return;
  }

  console.log("Report study ID:", studyId);

  try {
    /*
     * Fetch persisted MedGemma report.
     */

    const apiData = await fetchMedGemmaReport(studyId);

    /*
     * Render complete structured report.
     */

    renderReport(apiData);

    console.log("Clinical report loaded successfully.");
  } catch (error) {
    renderReportError(error.message);
  }
}

/* ============================================================
   START
   ============================================================ */

initializePDFButton();

initializeReportPage();
