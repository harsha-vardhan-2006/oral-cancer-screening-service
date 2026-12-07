/* Oral cancer screening frontend: upload -> Render gateway -> Kaggle GPU. */
(function () {
  "use strict";

  var CONFIG = window.ORAL_CONFIG || {};
  var overrideApi = new URLSearchParams(window.location.search).get("api");
  var API_BASE = (overrideApi || CONFIG.API_BASE || "").replace(/\/+$/, "");
  var MAX_EDGE = 1024; // client-side downscale keeps the Kaggle notebook small

  var el = {
    status: document.getElementById("backendStatus"),
    statusText: document.getElementById("backendStatusText"),
    modeButtons: Array.prototype.slice.call(document.querySelectorAll(".mode")),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    preview: document.getElementById("preview"),
    previewImage: document.getElementById("previewImage"),
    previewName: document.getElementById("previewName"),
    previewSize: document.getElementById("previewSize"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    resetBtn: document.getElementById("resetBtn"),
    actionHint: document.getElementById("actionHint"),
    progress: document.getElementById("progress"),
    steps: Array.prototype.slice.call(document.querySelectorAll("#steps li")),
    stageLabel: document.getElementById("stageLabel"),
    stageNote: document.getElementById("stageNote"),
    elapsed: document.getElementById("elapsed"),
    errorBox: document.getElementById("errorBox"),
    errorText: document.getElementById("errorText"),
    results: document.getElementById("results"),
    queueMeta: document.getElementById("queueMeta"),
    kaggleLink: document.getElementById("kaggleLink"),
  };

  var state = {
    mode: "both",
    blob: null,
    fileName: "",
    jobId: null,
    polling: null,
    startedAt: 0,
    ticker: null,
    busy: false,
  };

  /* ------------------------------ helpers ------------------------------ */
  function apiHeaders() {
    return CONFIG.API_KEY ? { "X-API-Key": CONFIG.API_KEY } : {};
  }

  function formatBytes(bytes) {
    if (!bytes) return "—";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function showError(message) {
    el.errorBox.hidden = false;
    el.errorText.textContent = String(message || "Unknown error");
  }

  function clearError() {
    el.errorBox.hidden = true;
    el.errorText.textContent = "";
  }

  function setBusy(busy) {
    state.busy = busy;
    el.analyzeBtn.disabled = busy || !state.blob;
    el.analyzeBtn.classList.toggle("busy", busy);
    el.analyzeBtn.querySelector(".btn-label").textContent = busy ? "Running…" : "Run analysis";
    el.resetBtn.hidden = busy || !state.blob;
  }

  function setStatus(stateName, text) {
    el.status.dataset.state = stateName;
    el.statusText.textContent = text;
  }

  /* --------------------------- backend health -------------------------- */
  function checkBackend() {
    var started = Date.now();
    var slowTimer = setTimeout(function () {
      setStatus("checking", "Waking backend…");
    }, 2500);

    fetch(API_BASE + "/health")
      .then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
      .then(function (data) {
        clearTimeout(slowTimer);
        if (data.ready) {
          setStatus("online", "Backend ready");
        } else {
          setStatus("offline", "Backend not configured");
          var missing = (data.missing_config || []).join(", ");
          if (missing) {
            showError("The Render service is running but missing: " + missing + ". Add them in the Render dashboard.");
          }
        }
        if (data.kernel_url) el.kaggleLink.href = data.kernel_url;
        if (data.queue) {
          el.queueMeta.textContent = "Queue: " + data.queue.running + " running · " + data.queue.queued + " waiting";
        }
      })
      .catch(function () {
        clearTimeout(slowTimer);
        var waited = Math.round((Date.now() - started) / 1000);
        setStatus("offline", "Backend unreachable");
        showError(
          "Could not reach the API at " + API_BASE + " (after " + waited + "s).\n" +
          "· Free Render services sleep; the first request can take ~50 seconds.\n" +
          "· Check that API_BASE in config.js matches your Render URL."
        );
      });
  }

  /* ----------------------------- selection ----------------------------- */
  el.modeButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      if (state.busy) return;
      state.mode = button.dataset.mode;
      el.modeButtons.forEach(function (other) {
        other.setAttribute("aria-checked", other === button ? "true" : "false");
      });
    });
  });

  function downscale(file) {
    return new Promise(function (resolve) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () {
        URL.revokeObjectURL(url);
        var scale = Math.min(1, MAX_EDGE / Math.max(img.width, img.height));
        if (scale >= 1 && file.size < 900 * 1024) return resolve(file);

        var canvas = document.createElement("canvas");
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        var ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(
          function (blob) {
            resolve(blob || file);
          },
          "image/jpeg",
          0.9
        );
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        resolve(file);
      };
      img.src = url;
    });
  }

  function acceptFile(file) {
    if (!file) return;
    if (!/^image\//.test(file.type)) {
      showError("That file is not an image. Use JPG, PNG or TIFF.");
      return;
    }
    clearError();
    downscale(file).then(function (blob) {
      state.blob = blob;
      state.fileName = file.name || "image.jpg";
      el.previewImage.src = URL.createObjectURL(blob);
      el.previewName.textContent = state.fileName;
      el.previewSize.textContent = formatBytes(blob.size);
      el.preview.hidden = false;
      el.dropzoneEmpty.hidden = true;
      el.actionHint.textContent =
        "Ready. The image is sent to your Render gateway, which starts a Kaggle GPU run.";
      setBusy(false);
    });
  }

  el.fileInput.addEventListener("change", function (event) {
    acceptFile(event.target.files && event.target.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (name) {
    el.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      el.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(function (name) {
    el.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      el.dropzone.classList.remove("dragover");
    });
  });
  el.dropzone.addEventListener("drop", function (event) {
    if (state.busy) return;
    acceptFile(event.dataTransfer.files && event.dataTransfer.files[0]);
  });

  el.resetBtn.addEventListener("click", function () {
    if (state.busy) return;
    state.blob = null;
    state.fileName = "";
    el.fileInput.value = "";
    el.preview.hidden = true;
    el.dropzoneEmpty.hidden = false;
    el.progress.hidden = true;
    el.resetBtn.hidden = true;
    el.analyzeBtn.disabled = true;
    el.actionHint.textContent = "The GPU starts only when you press Run analysis, so idle time costs no quota.";
    clearError();
    el.results.innerHTML = "";
    var empty = document.createElement("div");
    empty.className = "card empty";
    empty.innerHTML =
      '<div class="empty-mark" aria-hidden="true">' +
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">' +
      '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/></svg></div>' +
      "<h2>No analysis yet</h2><p>Results appear here with the probability from each model, " +
      "the decision threshold used, and the checkpoint that produced it.</p>";
    el.results.appendChild(empty);
  });

  /* ------------------------------ progress ----------------------------- */
  var STAGE_TO_STEP = {
    queued: 0,
    preparing: 0,
    pushing: 0,
    kaggle_queued: 1,
    gpu_running: 2,
    collecting: 3,
    done: 3,
    error: -1,
  };

  function renderProgress(stage, label, note) {
    var step = STAGE_TO_STEP[stage];
    if (typeof step !== "number") step = 0;
    el.steps.forEach(function (item, index) {
      item.classList.remove("active", "done");
      if (step < 0) return;
      if (index < step) item.classList.add("done");
      if (index === step && stage !== "done") item.classList.add("active");
      if (index === step && stage === "done") item.classList.add("done");
    });
    el.stageLabel.textContent = label || "";
    el.stageNote.textContent = note || "";
  }

  function startTicker() {
    stopTicker();
    state.startedAt = Date.now();
    state.ticker = setInterval(function () {
      var seconds = Math.round((Date.now() - state.startedAt) / 1000);
      el.elapsed.textContent = seconds + "s";
    }, 1000);
    el.elapsed.textContent = "0s";
  }

  function stopTicker() {
    if (state.ticker) clearInterval(state.ticker);
    state.ticker = null;
  }

  /* -------------------------------- upload ----------------------------- */
  function runAnalysis() {
    if (!state.blob || state.busy) return;
    clearError();
    el.results.innerHTML = "";
    el.progress.hidden = false;
    renderProgress("preparing", "Uploading your image…", "Render will package it for Kaggle.");
    setBusy(true);
    startTicker();

    var form = new FormData();
    form.append("file", state.blob, state.fileName || "image.jpg");
    form.append("mode", state.mode);

    fetch(API_BASE + "/api/predict", {
      method: "POST",
      body: form,
      headers: apiHeaders(),
    })
      .then(function (response) {
        return response.json().catch(function () {
          return {};
        }).then(function (body) {
          if (!response.ok) throw new Error(body.detail || "HTTP " + response.status);
          return body;
        });
      })
      .then(function (body) {
        state.jobId = body.job_id;
        if (body.queue_position > 0) {
          renderProgress("queued", "Waiting for the GPU slot…", body.queue_position + " job(s) queued ahead of you.");
        }
        pollJob();
      })
      .catch(function (error) {
        fail(error.message);
      });
  }

  function pollJob() {
    stopPolling();
    state.polling = setInterval(fetchJob, 3000);
    fetchJob();
  }

  function stopPolling() {
    if (state.polling) clearInterval(state.polling);
    state.polling = null;
  }

  function fetchJob() {
    if (!state.jobId) return;
    fetch(API_BASE + "/api/jobs/" + state.jobId)
      .then(function (response) {
        if (response.status === 404) throw new Error("This job is gone — the free Render service restarted. Please run the analysis again.");
        return response.json().then(function (body) {
          if (!response.ok) throw new Error(body.detail || "HTTP " + response.status);
          return body;
        });
      })
      .then(function (job) {
        renderProgress(job.stage, job.stage_label, job.message);
        if (job.status === "done") {
          stopPolling();
          stopTicker();
          setBusy(false);
          renderResult(job.result);
        } else if (job.status === "error") {
          stopPolling();
          stopTicker();
          setBusy(false);
          fail(job.error || "The analysis failed.");
        }
      })
      .catch(function (error) {
        // Transient network errors: keep polling a few times before giving up.
        if (/gone|Failed to fetch|404/.test(error.message)) {
          stopPolling();
          stopTicker();
          setBusy(false);
          fail(error.message);
        }
      });
  }

  function fail(message) {
    renderProgress("error", "Analysis failed", "");
    showError(message);
    if (!el.results.children.length) {
      renderPlaceholder("The analysis did not complete. Fix the message above and try again.");
    }
  }

  /* -------------------------------- render ----------------------------- */
  function renderPlaceholder(text) {
    var card = document.createElement("div");
    card.className = "card empty";
    card.innerHTML = "<h2>No result</h2><p></p>";
    card.querySelector("p").textContent = text;
    el.results.innerHTML = "";
    el.results.appendChild(card);
  }

  function renderResult(result) {
    if (!result || !result.results) {
      renderPlaceholder("The backend returned no predictions.");
      return;
    }

    el.results.innerHTML = "";
    var combined = result.combined || {};
    var positive = combined.verdict === "review_recommended";

    var banner = document.createElement("div");
    banner.className = "card verdict " + (positive ? "positive" : "negative");
    banner.innerHTML =
      '<span class="verdict-badge">' + (positive ? "⚠️" : "✅") + "</span>" +
      "<div><h3>" +
      (positive ? "Review recommended" : "No suspicious findings") +
      "</h3><p></p></div>";
    banner.querySelector("p").textContent = combined.explanation || "";
    el.results.appendChild(banner);

    result.results.forEach(function (item) {
      el.results.appendChild(renderModelCard(item));
    });

    var meta = document.createElement("div");
    meta.className = "card";
    meta.innerHTML =
      '<div class="metrics">' +
      metric("GPU", result.gpu || "unknown") +
      metric("Device", result.device || "—") +
      metric("Total time", (result.total_ms ? (result.total_ms / 1000).toFixed(2) : "—") + " s") +
      metric("Torch", result.torch || "—") +
      "</div>" +
      '<p class="model-note">Running on a Kaggle GPU session started for this request. ' +
      "Sessions are created on demand, so results take 1–4 minutes.</p>";
    el.results.appendChild(meta);

    el.queueMeta.textContent = "";
  }

  function metric(label, value) {
    return (
      '<div class="metric"><span>' + label + "</span><strong title=\"" +
      escapeHtml(value) + '">' + escapeHtml(value) + "</strong></div>"
    );
  }

  function renderModelCard(item) {
    var probability = typeof item.probability === "number" ? item.probability : 0;
    var threshold = typeof item.threshold === "number" ? item.threshold : 0.5;
    var card = document.createElement("div");
    card.className = "card result-card" + (item.positive ? " is-positive" : "");

    card.innerHTML =
      '<div class="result-top">' +
      "<div><h3>" + escapeHtml(item.display_name || item.key) +
      '</h3><span class="dataset">' + escapeHtml(item.dataset || "") + "</span></div>" +
      '<span class="badge ' + (item.positive ? "positive" : "negative") + '">' +
      escapeHtml(item.prediction || (item.positive ? "cancer" : "non_cancer")) +
      "</span></div>" +
      '<div class="prob-row">' +
      '<span class="prob-value">' + (probability * 100).toFixed(1) + "%</span>" +
      '<span class="prob-label">P(cancer)</span></div>' +
      '<div class="bar"><div class="bar-fill" style="width:' +
      Math.max(1, Math.min(100, probability * 100)) + '%"></div>' +
      '<div class="bar-threshold" style="left:' + (threshold * 100).toFixed(1) + '%" title="threshold"></div></div>' +
      '<div class="metrics">' +
      metric("Threshold", threshold.toFixed(2)) +
      metric("Confidence", ((item.confidence || Math.max(probability, 1 - probability)) * 100).toFixed(1) + "%") +
      metric("Latency", (item.latency_ms || 0) + " ms") +
      metric("Checkpoint", item.checkpoint || "—") +
      "</div>";

    return card;
  }

  function escapeHtml(value) {
    return String(value === undefined || value === null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* -------------------------------- boot ------------------------------- */
  el.analyzeBtn.addEventListener("click", runAnalysis);
  setBusy(false);
  checkBackend();

  if (!API_BASE) {
    showError("API_BASE is not set in config.js. Point it at your Render service URL.");
  }
})();
