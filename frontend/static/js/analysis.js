const progressBar = document.getElementById("progressBar");
const analysisStatus = document.getElementById("analysisStatus");
const analysisError = document.getElementById("analysisError");
const analysisErrorText = document.getElementById("analysisErrorText");
function updateAnalysisProgress(percentage, message) { if (progressBar) progressBar.style.width = `${percentage}%`; if (analysisStatus) analysisStatus.textContent = message; }
function setStep(id, state) { const element = document.getElementById(id); if (!element) return; element.classList.toggle("active", state === "active"); element.classList.toggle("completed", state === "completed"); }
function setAnalysisError(message) {
    if (analysisErrorText) {
        analysisErrorText.textContent = message;
    } else if (analysisError) {
        analysisError.textContent = message;
    }
    if (analysisError) showElement(analysisError);
}
async function runAnalysis() {
    const studyId = sessionStorage.getItem("studyId");
    if (!studyId) { setAnalysisError("No uploaded MRI study was found. Please return to the upload page."); return; }
    try {
        updateAnalysisProgress(10, "MRI study uploaded. Preparing the four MRI modalities..."); setStep("stepPreprocessing", "active"); setStep("stepClassification", "active");
        updateAnalysisProgress(35, "Running multi-modal tumor classification...");
        const response = await fetch(`/api/analysis/${encodeURIComponent(studyId)}`, { method: "POST" });
        const data = await response.json();
        if (!response.ok || data.status !== "success") throw new Error(data.message || "MRI analysis failed.");
        sessionStorage.setItem("analysisResult", JSON.stringify(data)); setStep("stepPreprocessing", "completed");
        updateAnalysisProgress(65, "Classification complete. Processing segmentation...");
        setStep("stepSegmentation", data.segmentation?.available ? "active" : "completed");
        if (data.segmentation?.available) { updateAnalysisProgress(85, "Generating tumor segmentation and quantitative analysis..."); setStep("stepSegmentation", "completed"); }
        setStep("stepReport", "active"); updateAnalysisProgress(100, "Analysis complete. Preparing results..."); setStep("stepReport", "completed");
        try { sessionStorage.setItem("analysisDate", new Date().toISOString()); } catch (_) {}
        window.location.href = "/results";
    } catch (error) { updateAnalysisProgress(0, "Analysis failed."); setAnalysisError(error.message); }
}
runAnalysis();
