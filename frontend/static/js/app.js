/*
 * BrainTumor-VLM global frontend utilities.
 */

function showElement(element) {
    if (element) {
        element.classList.remove("hidden");
    }
}


function hideElement(element) {
    if (element) {
        element.classList.add("hidden");
    }
}


function getQueryParameter(name) {

    const params = new URLSearchParams(
        window.location.search
    );

    return params.get(name);
}