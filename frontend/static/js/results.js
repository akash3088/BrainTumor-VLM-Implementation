/* ============================================================
   BRAIN TUMOR VLM — RESULTS PAGE
   ============================================================ */

const storedUpload = sessionStorage.getItem("mriUploadResult");
const storedAnalysis = sessionStorage.getItem("analysisResult");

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

/* ============================================================
   IMAGE LOADER
   ============================================================ */

function setImage(id, path, studyId) {
  const image = document.getElementById(id);

  if (!image) {
    console.warn(`Image element not found: ${id}`);
    return;
  }

  if (!path || !studyId) {
    console.warn(`Cannot load image "${id}".`, {
      path: path,
      studyId: studyId,
    });

    return;
  }

  const imageUrl =
    `/api/analysis/output?study_id=${encodeURIComponent(studyId)}` +
    `&path=${encodeURIComponent(path)}`;

  console.log(`Loading ${id}:`, imageUrl);

  image.onload = function () {
    console.log(`Loaded ${id}`);

    image.style.display = "block";

    const container = image.closest(".image-container");

    if (container) {
      const placeholder = container.querySelector(".image-placeholder");

      if (placeholder) {
        placeholder.style.display = "none";
      }
    }
  };

  image.onerror = function () {
    console.error(`FAILED to load ${id}:`, imageUrl);

    image.style.display = "none";

    const container = image.closest(".image-container");

    if (container) {
      const placeholder = container.querySelector(".image-placeholder");

      if (placeholder) {
        placeholder.style.display = "block";
        placeholder.textContent = "Unable to load visualization";
      }
    }
  };

  image.src = imageUrl;
}

/* ============================================================
   MRI UPLOAD INFORMATION
   ============================================================ */

function loadUploadInformation() {
  if (!storedUpload) {
    console.warn("No mriUploadResult found in sessionStorage.");
    return;
  }

  try {
    const data = JSON.parse(storedUpload);

    const study = data.study || {};
    const modalities = study.modalities || {};

    const first =
      modalities.t1n ||
      modalities.t1c ||
      modalities.t2w ||
      modalities.t2f ||
      modalities.pit_t1w;

    setText("resultFile", data.file?.original_name || "Patient MRI ZIP");

    if (!first) {
      return;
    }

    setText(
      "resultDimensions",
      Array.isArray(first.shape) ? first.shape.length : "-",
    );

    setText(
      "resultShape",
      Array.isArray(first.shape) ? first.shape.join(" × ") : "-",
    );

    setText(
      "resultVoxelSize",
      Array.isArray(first.voxel_sizes)
        ? first.voxel_sizes.join(" × ") + " mm"
        : "-",
    );
  } catch (error) {
    console.error("Unable to load MRI upload information:", error);
  }
}

/* ============================================================
   GET ANALYSIS RESULT
   ============================================================ */

async function getAnalysisResult() {
  /*
   * First try sessionStorage.
   */

  if (storedAnalysis) {
    try {
      const sessionData = JSON.parse(storedAnalysis);

      console.log("SessionStorage analysis result:", sessionData);

      /*
       * If Grad-CAM already exists, use it directly.
       */

      if (sessionData.gradcam && typeof sessionData.gradcam === "object") {
        console.log("Grad-CAM found in sessionStorage.");

        return sessionData;
      }

      /*
       * Grad-CAM is missing from sessionStorage.
       * Recover the complete result from Flask.
       */

      console.warn("Grad-CAM missing from sessionStorage.");

      if (sessionData.study_id) {
        return await fetchCompleteAnalysisResult(sessionData.study_id);
      }
    } catch (error) {
      console.error("Invalid analysisResult in sessionStorage:", error);
    }
  }

  /*
   * If sessionStorage does not contain the result,
   * try the studyId stored separately.
   */

  const studyId = sessionStorage.getItem("studyId");

  if (studyId) {
    console.log("Recovering analysis using studyId:", studyId);

    return await fetchCompleteAnalysisResult(studyId);
  }

  throw new Error("No MRI analysis result or study ID was found.");
}

/* ============================================================
   FETCH COMPLETE ANALYSIS RESULT FROM FLASK
   ============================================================ */

async function fetchCompleteAnalysisResult(studyId) {
  const url = `/api/analysis/${encodeURIComponent(studyId)}`;

  console.log("Fetching complete analysis result:", url);

  const response = await fetch(url, {
    method: "GET",
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(`Unable to retrieve analysis result (${response.status}).`);
  }

  const data = await response.json();

  console.log("Complete analysis result from Flask:", data);

  console.log("Grad-CAM from Flask:", data.gradcam);

  /*
   * Keep the recovered result in sessionStorage.
   * This makes the Results page consistent on refresh.
   */

  sessionStorage.setItem("analysisResult", JSON.stringify(data));

  return data;
}

/* ============================================================
   CLASSIFICATION
   ============================================================ */

function renderClassification(data) {
  const classification = data.classification || {};

  setText(
    "tumorDetection",
    classification.tumor_type ? "Tumor detected" : "No classification",
  );

  setText("tumorType", classification.tumor_type || "-");

  setText(
    "confidence",
    classification.confidence_percent != null
      ? `${Number(classification.confidence_percent).toFixed(2)}%`
      : "-",
  );
}

/* ============================================================
   SEGMENTATION
   ============================================================ */

function renderSegmentation(data, studyId) {
  const segmentation = data.segmentation || {};

  const model = document.getElementById("segmentationModel");

  if (model) {
    model.textContent = segmentation.available
      ? `${segmentation.model} selected automatically.`
      : segmentation.message ||
        segmentation.reason ||
        "Segmentation is not available.";
  }

  /*
   * Segmentation unavailable.
   */

  if (!segmentation.available) {
    const tumorMask = document.getElementById("tumorMask");

    const section = tumorMask?.closest(".result-card");

    if (section) {
      section.style.display = "none";
    }

    return;
  }

  /*
   * Segmentation available.
   */

  const analysis = segmentation.tumor_analysis || {};

  setText(
    "tumorArea",
    analysis.tumor_area_mm2 != null
      ? `${Number(analysis.tumor_area_mm2).toFixed(2)} mm² (${Number(
          analysis.tumor_area_percent || 0,
        ).toFixed(2)}%)`
      : "-",
  );

  setText(
    "tumorVolume",
    analysis.approximate_slice_volume_cm3 != null
      ? `${Number(analysis.approximate_slice_volume_cm3).toFixed(
          4,
        )} cm³ (slice estimate)`
      : "-",
  );

  setText("tumorLocation", analysis.approximate_location || "-");

  /*
   * Existing U-Net visualizations.
   *
   * DO NOT CHANGE THEIR BACKEND PATHS.
   */

  const visualization = segmentation.visualization || {};

  setImage("originalMRI", visualization.mri_image, studyId);

  setImage("tumorMask", visualization.tumor_mask, studyId);

  setImage("segmentationOverlay", visualization.segmentation_overlay, studyId);
}

/* ============================================================
   GRAD-CAM
   ============================================================ */

function renderGradCAM(data, studyId) {
  const section = document.getElementById("gradcamSection");

  const gradcam = data.gradcam || null;

  console.log("Rendering Grad-CAM:", gradcam);

  /*
   * No Grad-CAM.
   */

  if (!gradcam || gradcam.available !== true) {
    console.warn("Grad-CAM result is missing from the frontend data.", gradcam);

    /*
     * IMPORTANT:
     * Do NOT hide the Grad-CAM section.
     *
     * The backend may already have generated the
     * Grad-CAM visualization files even if the
     * current frontend analysis object does not
     * contain the Grad-CAM metadata.
     */

    if (section) {
      section.style.display = "";
    }

    setText("gradcamClass", data.classification?.tumor_type || "-");

    setText("gradcamConfidence", "-");

    setText("gradcamSlice", "-");

    const interpretation = document.getElementById("gradcamInterpretation");

    if (interpretation) {
      interpretation.textContent =
        "Grad-CAM visualization was generated by " +
        "the analysis backend. Visualization metadata " +
        "is currently unavailable in the frontend result.";
    }

    return;
  }

  /*
   * Grad-CAM IS available.
   */

  if (section) {
    section.style.display = "";
  }

  /* ----------------------------------------------------------
     Explained class
     ---------------------------------------------------------- */

  const explainedClass =
    gradcam.target_class ||
    gradcam.predicted_class ||
    data.classification?.tumor_type ||
    "-";

  setText("gradcamClass", explainedClass);

  /* ----------------------------------------------------------
     Confidence
     ---------------------------------------------------------- */

  setText(
    "gradcamConfidence",
    gradcam.confidence_percent != null
      ? `${Number(gradcam.confidence_percent).toFixed(2)}%`
      : "-",
  );

  /* ----------------------------------------------------------
     Slice
     ---------------------------------------------------------- */

  setText(
    "gradcamSlice",
    gradcam.slice_number != null ? `Slice ${gradcam.slice_number}` : "-",
  );

  /* ----------------------------------------------------------
     Interpretation
     ---------------------------------------------------------- */

  const interpretation = document.getElementById("gradcamInterpretation");

  if (interpretation) {
    interpretation.textContent =
      `Grad-CAM explanation for the ` +
      `${explainedClass} prediction. ` +
      `The highlighted regions represent ` +
      `areas that contributed to the ` +
      `Swin Transformer classification decision.`;
  }

  /* ==========================================================
     RAW GRAD-CAM HEATMAP
     ========================================================== */

  setImage("gradcamHeatmap", gradcam.heatmap, studyId);

  /* ==========================================================
     RAW GRAD-CAM OVERLAY
     ========================================================== */

  setImage("gradcamOverlay", gradcam.overlay, studyId);

  /* ==========================================================
     TUMOR-FOCUSED GRAD-CAM HEATMAP
     ========================================================== */

  if (gradcam.tumor_focused === true && gradcam.tumor_focused_heatmap) {
    setImage(
      "gradcamTumorFocusedHeatmap",
      gradcam.tumor_focused_heatmap,
      studyId,
    );
  } else {
    console.warn("Tumor-focused Grad-CAM heatmap unavailable.");
  }

  /* ==========================================================
     TUMOR-FOCUSED GRAD-CAM OVERLAY
     ========================================================== */

  if (gradcam.tumor_focused === true && gradcam.tumor_focused_overlay) {
    setImage(
      "gradcamTumorFocusedOverlay",
      gradcam.tumor_focused_overlay,
      studyId,
    );
  } else {
    console.warn("Tumor-focused Grad-CAM overlay unavailable.");
  }
}

/* ============================================================
   MEDGEMMA REPORT API
   ============================================================ */

async function fetchMedGemmaReport(studyId) {
  if (!studyId) {
    return null;
  }

  const url = `/api/analysis/report?study_id=${encodeURIComponent(studyId)}`;

  console.log("Fetching MedGemma report:", url);

  try {
    const response = await fetch(url, {
      method: "GET",
      cache: "no-store",
    });

    /*
     * A 404 means this study does not have a persisted
     * MedGemma report. This is not allowed to break the
     * existing Results page.
     */

    if (response.status === 404) {
      console.warn("MedGemma report is not available for this study.");

      return null;
    }

    if (!response.ok) {
      throw new Error(
        `Unable to retrieve MedGemma report (${response.status}).`,
      );
    }

    const data = await response.json();

    console.log("MedGemma report from Flask:", data);

    /*
     * Expected API structure:
     *
     * data
     *   └── report
     *         └── report
     *               ├── findings
     *               ├── ai_assisted_impression
     *               ├── quantitative_analysis
     *               ├── explainability
     *               └── limitations
     */

    if (data && data.available === true && data.report) {
      sessionStorage.setItem("analysisReport", JSON.stringify(data));

      return data;
    }

    console.warn("MedGemma report API returned no available report.");

    return null;
  } catch (error) {
    /*
     * Do NOT allow report retrieval failure to
     * break Classification / Segmentation / Grad-CAM.
     */

    console.error("Unable to load MedGemma report:", error);

    return null;
  }
}

/* ============================================================
   REPORT SUMMARY
   ============================================================ */

function renderReportSummary(data, medgemmaData = null) {
  const summary = document.getElementById("reportSummary");

  if (!summary) {
    return;
  }

  /*
   * ----------------------------------------------------------
   * Preferred source:
   * Persisted MedGemma report
   * ----------------------------------------------------------
   */

  const persistedReport = medgemmaData?.report || null;

  const report = persistedReport?.report || null;

  if (report && typeof report === "object") {
    const findings = report.findings || "";

    const impression = report.ai_assisted_impression || "";

    const reportParts = [];

    if (findings) {
      reportParts.push(`FINDINGS\n${findings}`);
    }

    if (impression) {
      reportParts.push(
        `RADIOLOGICAL IMPRESSION (AI-ASSISTED)\n${impression}`
      );
    }

    /*
     * Only replace the existing summary if
     * actual MedGemma content was returned.
     */

    if (reportParts.length > 0) {
      summary.textContent = reportParts.join("\n\n");

      return;
    }
  }

  /*
   * ----------------------------------------------------------
   * Safe fallback:
   *
   * Preserve the previous Results-page behaviour
   * if the MedGemma report is unavailable.
   * ----------------------------------------------------------
   */

  const classification = data.classification || {};

  const segmentation = data.segmentation || {};

  const tumorType = classification.tumor_type || "Unknown";

  if (segmentation.available) {
    const tumorArea = Number(
      segmentation.tumor_analysis?.tumor_area_percent || 0,
    ).toFixed(2);

    summary.textContent =
      `${tumorType} classification. ` +
      `Segmentation was performed using ${segmentation.model}. ` +
      `Tumor area: ${tumorArea}% of the analyzed slice.`;
  } else {
    summary.textContent =
      `${tumorType} classification. ` +
      `${
        segmentation.message ||
        segmentation.reason ||
        "Segmentation was not available."
      }`;
  }
}

/* ============================================================
   MAIN RESULTS INITIALIZATION
   ============================================================ */

async function initializeResultsPage() {
  console.log("================================================");

  console.log("BrainTumor-VLM Results Page");

  console.log("================================================");

  /*
   * MRI upload information.
   */

  loadUploadInformation();

  try {
    /*
     * Get the complete analysis result.
     */

    const data = await getAnalysisResult();

    /*
     * Determine study ID.
     *
     * Prefer API result.
     * Fall back to sessionStorage.
     */

    const studyId = data.study_id || sessionStorage.getItem("studyId");

    if (!studyId) {
      throw new Error("Study ID is missing from the analysis result.");
    }

    console.log("Final study ID:", studyId);

    console.log("Final analysis result:", data);

    console.log("Final Grad-CAM:", data.gradcam);

    /*
     * ----------------------------------------------------------
     * Fetch the persisted MedGemma report separately.
     *
     * IMPORTANT:
     * The existing analysis response is NOT changed.
     * This is an additional read-only request to the
     * Phase 6.22 Report API.
     * ----------------------------------------------------------
     */

    const medgemmaReport = await fetchMedGemmaReport(studyId);

    /*
     * ----------------------------------------------------------
     * Render all existing result sections.
     * ----------------------------------------------------------
     */

    renderClassification(data);

    renderSegmentation(data, studyId);

    renderGradCAM(data, studyId);

    renderReportSummary(data, medgemmaReport);
  } catch (error) {
    console.error("Unable to initialize Results page:", error);
  }
}

/* ============================================================
   PDF BUTTON
   ============================================================ */

const pdfButton = document.getElementById("downloadPdfButton");

if (pdfButton) {
  pdfButton.addEventListener("click", function (event) {
    event.preventDefault();

    window.location.href = "/report";
  });
}

/* ============================================================
   START
   ============================================================ */

initializeResultsPage();
