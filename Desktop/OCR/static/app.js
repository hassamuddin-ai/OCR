const fileInput = document.getElementById("fileInput");
const extractBtn = document.getElementById("extractBtn");
const fileName = document.getElementById("fileName");
const output = document.getElementById("output");
const processedOutput = document.getElementById("processedOutput");
const copyBtn = document.getElementById("copyBtn");
const saveTxtBtn = document.getElementById("saveTxtBtn");
const progressWrap = document.getElementById("progressWrap");
const progressFill = document.getElementById("progressFill");
const progressLabel = document.getElementById("progressLabel");
const progressCount = document.getElementById("progressCount");
 
let selectedFile = null;
let extractedText = "";
let pollTimer = null;
 
async function processWithOtherProject(text) {
  processedOutput.textContent = "Sending extracted text to other project…";
  processedOutput.classList.add("output--loading");
  try {
    const response = await fetch("/api/process-extracted", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Integration processing failed.");
    }
    processedOutput.textContent = JSON.stringify(data.processed_data, null, 2);
  } catch (error) {
    processedOutput.textContent = `Error: ${error.message}`;
  } finally {
    processedOutput.classList.remove("output--loading");
  }
}
 
function resetProgress() {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  progressWrap.hidden = true;
  progressWrap.classList.remove("is-running", "is-done", "is-error");
  progressFill.style.width = "0%";
  progressLabel.textContent = "Starting…";
  progressCount.textContent = "0 / 0 pages";
}
 
function updateProgress(status, progressStr) {
  const [doneStr, totalStr] = (progressStr || "0/0").split("/");
  const done = parseInt(doneStr, 10) || 0;
  const total = parseInt(totalStr, 10) || 0;
  const percent = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
 
  progressWrap.hidden = false;
  progressFill.style.width = `${percent}%`;
  progressCount.textContent = total > 0 ? `${done} / ${total} pages` : "Preparing…";
 
  if (status === "queued") {
    progressLabel.textContent = "Queued…";
    progressWrap.classList.remove("is-running");
  } else if (status === "running") {
    progressLabel.textContent = "Extracting…";
    progressWrap.classList.add("is-running");
  }
}
 
fileInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0] || null;
  selectedFile = file;
  fileName.textContent = file ? file.name : "No file selected";
  extractBtn.disabled = !file;
  copyBtn.disabled = true;
  saveTxtBtn.disabled = true;
  extractedText = "";
  processedOutput.textContent = "Processed data will appear here automatically.";
  resetProgress();
});
 
async function extractViaJob(file) {
  const formData = new FormData();
  formData.append("file", file);
 
  const startResponse = await fetch("/api/extract-pdf-job", { method: "POST", body: formData });
  const startData = await startResponse.json();
  if (!startResponse.ok) {
    const err = new Error(startData.detail || "Extraction failed.");
    err.status = startResponse.status;
    throw err;
  }
 
  const jobId = startData.job_id;
  updateProgress("queued", "0/0");
 
  return new Promise((resolve, reject) => {
    const poll = async () => {
      try {
        const response = await fetch(`/api/extract-pdf-job/${jobId}`);
        const data = await response.json();
        if (!response.ok) {
          const err = new Error(data.detail || "Extraction failed.");
          err.status = response.status;
          throw err;
        }
 
        updateProgress(data.status, data.progress);
 
        if (data.status === "done") {
          progressWrap.classList.remove("is-running");
          progressWrap.classList.add("is-done");
          progressLabel.textContent = "Done";
          progressFill.style.width = "100%";
          resolve(data.text || "");
          return;
        }
 
        if (data.status === "error") {
          progressWrap.classList.remove("is-running");
          progressWrap.classList.add("is-error");
          progressLabel.textContent = "Stopped";
          const err = new Error(data.error || "Extraction failed.");
          err.status = data.error_type === "page_limit" ? 400 : 500;
          reject(err);
          return;
        }
 
        pollTimer = setTimeout(poll, 900);
      } catch (error) {
        reject(error);
      }
    };
    poll();
  });
}
 
extractBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
 
  extractBtn.disabled = true;
  copyBtn.disabled = true;
  output.textContent = "Extracting text…";
  output.classList.add("output--loading");
  output.classList.remove("output--warning");
  resetProgress();
 
  const isPdf = /\.pdf$/i.test(selectedFile.name);
 
  try {
    if (isPdf) {
      extractedText = await extractViaJob(selectedFile);
    } else {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const response = await fetch("/api/extract", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) {
        const err = new Error(data.detail || "Extraction failed.");
        err.status = response.status;
        throw err;
      }
      extractedText = data.text || "";
    }
 
    output.textContent = extractedText || "(No text found)";
    copyBtn.disabled = false;
    saveTxtBtn.disabled = !extractedText;
    // Disabled: no second project running on port 8001 right now.
    // Re-enable this once you have that service running.
    // if (extractedText) {
    //   await processWithOtherProject(extractedText);
    // }
    processedOutput.textContent = "Processing step disabled (no processor service running).";
  } catch (error) {
    extractedText = "";
    if (error.status === 400) {
      // Expected, user-actionable cases (e.g. PDF over the page limit) —
      // show the message plainly, without the generic "Error:" prefix.
      output.textContent = error.message;
      output.classList.add("output--warning");
    } else {
      output.textContent = `Error: ${error.message}`;
    }
    processedOutput.textContent = "Processed data will appear here automatically.";
  } finally {
    output.classList.remove("output--loading");
    extractBtn.disabled = false;
  }
});
 
copyBtn.addEventListener("click", async () => {
  const text = output.textContent || "";
  if (!text || text.startsWith("Error:")) return;
  await navigator.clipboard.writeText(text);
  copyBtn.textContent = "Copied!";
  setTimeout(() => {
    copyBtn.textContent = "Copy to clipboard";
  }, 1000);
});
 
saveTxtBtn.addEventListener("click", () => {
  const text = output.textContent || "";
  if (!text || text.startsWith("Error:")) return;
 
  const baseName = selectedFile ? selectedFile.name.replace(/\.[^/.]+$/, "") : "extracted-text";
  const downloadName = `${baseName}.txt`;
 
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
 
  const link = document.createElement("a");
  link.href = url;
  link.download = downloadName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
});
 