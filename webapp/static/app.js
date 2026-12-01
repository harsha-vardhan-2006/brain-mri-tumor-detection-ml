(function () {
  "use strict";

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file");
  const preview = document.getElementById("preview");
  const placeholder = document.getElementById("placeholder");
  const clearBtn = document.getElementById("clear");
  const analyzeBtn = document.getElementById("analyze");
  const btnLabel = analyzeBtn.querySelector(".btn-label");
  const spinner = analyzeBtn.querySelector(".spinner");
  const status = document.getElementById("status");

  const resultBox = document.getElementById("result");
  const resultEmpty = document.getElementById("result-empty");
  const verdict = document.getElementById("verdict");
  const verdictLabel = document.getElementById("verdict-label");
  const verdictConf = document.getElementById("verdict-conf");
  const lowConf = document.getElementById("low-conf");
  const subtypeRow = document.getElementById("subtype-row");
  const subtypeEl = document.getElementById("subtype");
  const probList = document.getElementById("prob-list");
  const resultThumb = document.getElementById("result-thumb");

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED = ["jpg", "jpeg", "png", "bmp", "tif", "tiff"];

  let selected = null;
  let objectUrl = null;
  let busy = false;

  function setStatus(msg, isError) {
    status.textContent = msg || "";
    status.classList.toggle("error", Boolean(isError));
  }

  function resetResult() {
    resultBox.hidden = true;
    resultEmpty.hidden = false;
    probList.innerHTML = "";
    lowConf.hidden = true;
    resultThumb.hidden = true;
  }

  function clearSelection() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    selected = null;
    fileInput.value = "";
    preview.hidden = true;
    preview.removeAttribute("src");
    placeholder.hidden = false;
    clearBtn.hidden = true;
    analyzeBtn.disabled = true;
    setStatus("");
    resetResult();
  }

  function selectFile(file) {
    if (!file) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED.includes(ext)) {
      setStatus("Unsupported file type. Use JPG, PNG, BMP or TIFF.", true);
      return;
    }
    if (file.size > MAX_BYTES) {
      setStatus("That file is larger than 10 MB.", true);
      return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    selected = file;

    preview.src = objectUrl;
    preview.hidden = false;
    placeholder.hidden = true;
    clearBtn.hidden = false;
    analyzeBtn.disabled = false;
    setStatus(file.name + " · " + (file.size / 1024).toFixed(0) + " KB");
    resetResult();
  }

  function pct(x) {
    return (x * 100).toFixed(1) + "%";
  }

  function renderResult(data) {
    resultEmpty.hidden = true;
    resultBox.hidden = false;

    const tumor = data.tumor_detected;
    verdict.className = "verdict " + (tumor ? "tumor" : "clear");
    verdictLabel.textContent = data.prediction;
    verdictConf.textContent =
      data.confidence != null ? "confidence " + pct(data.confidence) : "";

    lowConf.hidden = !data.low_confidence;

    if (data.subtype) {
      subtypeEl.textContent = data.subtype;
      subtypeRow.hidden = false;
    } else {
      subtypeRow.hidden = true;
    }

    const entries = Object.entries(data.probabilities || {})
      .sort(function (a, b) { return b[1] - a[1]; });

    probList.innerHTML = "";
    entries.forEach(function (entry) {
      const name = entry[0];
      const value = entry[1];
      const li = document.createElement("li");
      if (name === data.top_class) li.className = "top";

      const nameEl = document.createElement("span");
      nameEl.className = "prob-name" + (name === data.top_class ? " top" : "");
      nameEl.textContent = name;

      const track = document.createElement("span");
      track.className = "prob-track";
      const fill = document.createElement("span");
      fill.className = "prob-fill";
      track.appendChild(fill);

      const val = document.createElement("span");
      val.className = "prob-val";
      val.textContent = pct(value);

      li.appendChild(nameEl);
      li.appendChild(track);
      li.appendChild(val);
      probList.appendChild(li);

      // animate the bar after it is in the DOM
      requestAnimationFrame(function () {
        fill.style.width = Math.max(1.5, value * 100).toFixed(1) + "%";
      });
    });

    if (objectUrl) {
      resultThumb.src = objectUrl;
      resultThumb.hidden = false;
    }
    resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function analyze() {
    if (!selected || busy) return;
    busy = true;
    analyzeBtn.disabled = true;
    btnLabel.textContent = "Analyzing…";
    spinner.hidden = false;
    setStatus("Running preprocessing, feature extraction and the model…", false);

    const form = new FormData();
    form.append("image", selected, selected.name);

    try {
      const resp = await fetch("/api/predict", { method: "POST", body: form });
      const data = await resp.json().catch(function () { return {}; });

      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "The server could not analyze this image (" + resp.status + ").");
      }
      renderResult(data);
      setStatus("Done · " + data.filename, false);
    } catch (err) {
      resetResult();
      setStatus(err.message || "Network error. Please try again.", true);
    } finally {
      busy = false;
      analyzeBtn.disabled = !selected;
      btnLabel.textContent = "Analyze image";
      spinner.hidden = true;
    }
  }

  /* ---------- events ---------- */
  dropzone.addEventListener("click", function () { fileInput.click(); });
  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  clearBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    clearSelection();
  });

  fileInput.addEventListener("change", function () {
    selectFile(fileInput.files && fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.add("dragging");
    });
  });
  ["dragleave", "dragend", "drop"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.remove("dragging");
    });
  });
  dropzone.addEventListener("drop", function (e) {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) selectFile(files[0]);
  });

  analyzeBtn.addEventListener("click", analyze);
  window.addEventListener("beforeunload", function () {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  });
})();
