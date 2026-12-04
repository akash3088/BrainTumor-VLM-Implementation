const mriFileInput = document.getElementById("mriFile");
const chooseFileButton = document.getElementById("chooseFileButton");
const dropZone = document.getElementById("dropZone");
const selectedFileContainer = document.getElementById("selectedFileContainer");
const selectedFile = document.getElementById("selectedFile");
const uploadForm = document.getElementById("mriUploadForm");
const uploadError = document.getElementById("uploadError");
const errorText = document.getElementById("errorText");
const removeFileBtn = document.getElementById("removeFileBtn");
const uploadButton = document.getElementById("uploadButton");

const MULTIMODAL_UPLOAD_ENDPOINT = "/api/upload/study";

function setButtonText(button, text) {
    if (!button) return;
    const span = button.querySelector("span");
    if (span) {
        span.textContent = text;
    } else {
        button.textContent = text;
    }
}

function showError(message) {
    if (!uploadError) return;
    if (errorText) {
        errorText.textContent = message;
    } else {
        uploadError.textContent = message;
    }
    showElement(uploadError);
}

function hideError() {
    hideElement(uploadError);
}

function resetUpload() {
    if (mriFileInput) mriFileInput.value = "";
    if (selectedFile) selectedFile.textContent = "-";
    hideElement(selectedFileContainer);
    hideError();
}

if (chooseFileButton) chooseFileButton.addEventListener("click", (e) => {
    e.stopPropagation();
    mriFileInput.click();
});

if (dropZone) {
    dropZone.addEventListener("click", (event) => {
        if (event.target !== chooseFileButton && !chooseFileButton.contains(event.target)) {
            mriFileInput.click();
        }
    });

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!dropZone.contains(e.relatedTarget)) {
            dropZone.classList.remove("dragover");
        }
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            mriFileInput.files = e.dataTransfer.files;
            mriFileInput.dispatchEvent(new Event("change", { bubbles: true }));
        }
    });
}

if (removeFileBtn) {
    removeFileBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetUpload();
    });
}

if (mriFileInput) {
    mriFileInput.addEventListener("change", () => {
        hideError();
        if (!mriFileInput.files.length) {
            hideElement(selectedFileContainer);
            return;
        }
        selectedFile.textContent = mriFileInput.files[0].name;
        showElement(selectedFileContainer);
    });
}

if (uploadForm) {
    uploadForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        hideError();
        if (!mriFileInput.files.length) {
            showError("Please select the patient MRI ZIP file.");
            return;
        }
        const file = mriFileInput.files[0];
        if (!file.name.toLowerCase().endsWith(".zip")) {
            showError("Please upload one ZIP containing T1N, T1C, T2W and T2F MRI volumes.");
            return;
        }
        const formData = new FormData();
        formData.append("file", file);
        if (uploadButton) {
            uploadButton.disabled = true;
            setButtonText(uploadButton, "Uploading & Processing...");
        }
        try {
            const response = await fetch(MULTIMODAL_UPLOAD_ENDPOINT, { method: "POST", body: formData });
            const data = await response.json();
            if (!response.ok || data.status !== "success") throw new Error(data.message || "MRI study upload failed.");
            if (!data.study || !data.study.study_id) throw new Error("Upload succeeded but no study ID was returned.");
            sessionStorage.setItem("mriUploadResult", JSON.stringify(data));
            sessionStorage.setItem("studyId", data.study.study_id);
            sessionStorage.removeItem("analysisResult");
            window.location.href = "/analysis";
        } catch (error) {
            showError(error.message);
            if (uploadButton) {
                uploadButton.disabled = false;
                setButtonText(uploadButton, "Upload & Begin Analysis");
            }
        }
    });
}
