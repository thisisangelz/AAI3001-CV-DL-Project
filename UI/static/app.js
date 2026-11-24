/* Canopy dashboard. Model output is supplied exclusively by the Python API. */
"use strict";

const $ = (id) => document.getElementById(id);
const icon = (name) => `<svg aria-hidden="true"><use href="#${name}"/></svg>`;
const escapeHTML = (value) => String(value).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const trackColors = ["#d4ee95", "#f2b485", "#88d4ce", "#bfa7e4", "#ef99ac", "#a8bfed"];
const actionColors = ["#7d9a58", "#d3a36d", "#9faaca", "#b19bbd", "#7bb9ae", "#d7bf79", "#a4bb8c", "#c6989e"];
const state = {config:null, video:null, result:null, resultId:null, jobId:null, busy:false, tracks:[], frameIndex:-1};
let toastTimer;
let hasVideoFrameCallback = false;
let dragDepth = 0;

function time(seconds, precise = false) {
  const s = Math.max(0, Number(seconds) || 0);
  const hours = Math.floor(s / 3600);
  const minutes = Math.floor(s / 60) % 60;
  const sec = Math.floor(s % 60);
  return `${hours ? `${hours}:` : ""}${String(minutes).padStart(2, "0")}:${String(sec).padStart(2, "0")}${precise ? `.${Math.floor((s % 1)*10)}` : ""}`;
}
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").hidden = true, 4500);
}
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
  $("message").hidden = !text;
}
async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}
function trackInfo(trackId) { return state.tracks.find((t) => t.id === trackId); }
function trackColor(trackId) { return trackColors[Math.max(0, state.tracks.findIndex((t) => t.id === trackId)) % trackColors.length]; }
function actionColor(name) {
  const names = state.result?.summary.actions.map((a) => a.name) || [];
  return actionColors[Math.max(0, names.indexOf(name)) % actionColors.length];
}
function selectedTrack(trackId) { return $("track-filter").value === "all" || $("track-filter").value === trackId; }
function actionText(obj) {
  return obj.actions.map((a) => a.name).join(" · ") ||
    (Object.hasOwn(obj,"action_source_frame") && obj.action_source_frame === null ? "Awaiting behaviour sample" : "No action label");
}

function selectedModels() {
  return {
    detector: state.config?.detectors.find((m) => m.id === $("detector-select").value),
    classifier: state.config?.classifiers.find((m) => m.id === $("classifier-select").value),
  };
}

function updateModelState() {
  const {detector, classifier} = selectedModels();
  const ready = Boolean(detector?.ready && classifier?.ready);
  $("model-status").textContent = ready ? "Both models ready" : "Models not connected";
  $("model-status").className = `badge ${ready ? "ready" : "neutral"}`;
  $("detector-status").textContent = detector?.status || "Choose a detector";
  $("classifier-status").textContent = classifier?.status || "Choose a classifier";
  $("run-button").disabled = state.busy || !state.video || !ready;
  $("run-button").title = ready ? "Run the selected detector and classifier on this video" : "Connect both models in Model setup first";
  $("upload-button").disabled = state.busy;
  $("load-demo").disabled = state.busy || !state.config?.demo_available;
  $("detector-select").disabled = state.busy;
  $("classifier-select").disabled = state.busy;
}

function setVideo(metadata) {
  state.video = metadata;
  localStorage.setItem("canopy-active-video", metadata.id);
  state.frameIndex = -1;
  const video = $("video");
  video.pause();
  video.src = metadata.url;
  video.poster = metadata.poster_url;
  video.load();
  $("empty-video").hidden = true;
  $("video-top-label").hidden = false;
  $("video-title").textContent = metadata.filename;
  $("video-title").title = metadata.filename;
  $("duration").textContent = time(metadata.duration);
  $("current-time").textContent = "00:00";
  $("seek").max = metadata.duration;
  $("seek").value = 0;
  $("seek").disabled = false;
  $("play-button").disabled = true;
  $("session-resolution").textContent = `${metadata.width} × ${metadata.height}`;
  $("session-fps").textContent = `${Number(metadata.fps.toFixed(2))} fps`;
  $("session-source").textContent = metadata.id === "demo" ? "ChimpACT" : "Your upload";
  $("metric-duration").textContent = time(metadata.duration);
  $("metric-frame-count").textContent = `${metadata.frame_count.toLocaleString()} source frames`;
  updateModelState();
}

function clearResult() {
  state.result = null;
  state.resultId = null;
  state.tracks = [];
  $("source-badge").hidden = true;
  $("result-origin").textContent = "Awaiting analysis";
  $("metric-tracks").textContent = "—";
  $("metric-actions").textContent = "—";
  $("metric-frames").textContent = "—";
  $("sampled-frames-label").textContent = "Observed frames";
  $("sample-note").textContent = "Awaiting analysis";
  $("tracks-label").textContent = "Tracks observed";
  $("tracks-note").textContent = "Track segments, not unique animals";
  $("overlay-kind").textContent = "SOURCE VIDEO";
  $("track-filter").innerHTML = '<option value="all">All chimps</option>';
  $("timeline").innerHTML = '<div class="quiet-empty">Your behaviour timeline will appear after analysis.</div>';
  $("distribution").innerHTML = '<div class="quiet-empty">No behaviour observations yet.</div>';
  $("track-table").innerHTML = '<tr><td colspan="5" class="quiet-empty">Analyse this video to see per-track statistics.</td></tr>';
  $("timeline-legend").replaceChildren();
  $("duration-note").textContent = "Statistics will be derived from your selected pipeline's observations.";
  $("live-observations").innerHTML = '<div class="quiet-empty">No predictions yet. Select a connected model and run analysis.</div>';
  $("visible-count").textContent = "0";
  $("context-note").innerHTML = `${icon("info")}<p>Preview your source video here. Connect a model to generate detections, tracks and behaviour predictions.</p>`;
  ["export-button", "previous-frame", "next-frame"].forEach((id) => $(id).disabled = true);
  drawOverlay(true);
}

function setResult(result, resultId) {
  clearResult();
  state.result = result;
  state.resultId = resultId;
  state.tracks = result.summary.tracks;
  if (state.video?.id !== result.video.id) setVideo(result.video);
  const demo = result.kind === "annotation_demo";
  // Demo/legacy results have no independent model selection to restore.
  if (result.detector_id && state.config.detectors.some((m) => m.id === result.detector_id)) $("detector-select").value = result.detector_id;
  if (result.classifier_id && state.config.classifiers.some((m) => m.id === result.classifier_id)) $("classifier-select").value = result.classifier_id;
  $("source-badge").hidden = false;
  $("source-badge").textContent = demo ? "Annotation demo" : result.model_name;
  $("source-badge").title = $("source-badge").textContent;
  $("source-badge").className = `badge ${demo ? "demo-badge" : "ready"}`;
  $("overlay-kind").textContent = demo ? "ANNOTATION PREVIEW" : "MODEL PREDICTIONS";
  $("result-origin").textContent = demo ? "Ground-truth demo" : result.model_name;
  $("result-origin").title = $("result-origin").textContent;
  $("metric-tracks").textContent = result.summary.track_count;
  $("metric-actions").textContent = result.summary.behaviour_count;
  $("metric-frames").textContent = result.summary.analysed_frames.toLocaleString();
  $("sampled-frames-label").textContent = demo ? "Annotated frames" : "Behaviour samples";
  $("sample-note").textContent = result.overlay_frames
    ? `Boxes: ${result.overlay_frames.length.toLocaleString()} frames · actions every ${Number(result.sample_step_seconds.toFixed(3))}s`
    : `Sampled every ${Number(result.sample_step_seconds.toFixed(3))}s`;
  $("tracks-label").textContent = demo ? "Annotated identities" : "Tracks observed";
  $("tracks-note").textContent = demo ? "Original ChimpACT target IDs" : "Track segments, not unique animals";
  $("duration-note").textContent = result.summary.duration_note;
  $("context-note").innerHTML = `${icon("info")}<p>${escapeHTML(demo ? "Source annotations, not predictions. Boxes appear only on exact labelled frames. Use the evidence-frame controls to inspect them." : result.overlay_frames ? "Boxes follow frame-specific detections. Behaviour labels update at the classifier sample rate. Anonymous tracks can fragment or switch identities." : "Overlays appear only within model-reported frame support. Anonymous tracks can fragment or switch identities.")}</p>`;
  $("track-filter").innerHTML += state.tracks.map((t) => `<option value="${escapeHTML(t.id)}">${escapeHTML(t.name)}</option>`).join("");
  $("export-button").disabled = false;
  $("previous-frame").disabled = !result.frames.length;
  $("next-frame").disabled = !result.frames.length;
  renderInsights();
  updateModelState();
  message(demo ? "Demo mode · Showing your local ChimpACT annotations. Upload a video and select the baseline detector and classifier to generate predictions." : result.note || "");
  drawOverlay(true);
}

function observationFrame(index) {
  if (!state.result || !state.video) return null;
  // Dense model overlays and sparse annotation demos both use supported frames.
  const frames = state.result.overlay_frames || state.result.frames;
  let low = 0, high = frames.length-1, found = -1;
  while (low <= high) {
    const mid = (low+high) >>> 1;
    if (frames[mid].frame_index <= index) {found=mid;low=mid+1;} else high=mid-1;
  }
  return found >= 0 && frames[found].end_frame > index ? frames[found] : null;
}

function drawOverlay(force = false, mediaTime = null) {
  const video = $("video");
  const canvas = $("overlay");
  const rect = $("video-stage").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * dpr);
  const height = Math.round(rect.height * dpr);
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; force = true; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!state.video) return;
  const index = Math.floor((mediaTime ?? video.currentTime) * state.video.fps + 0.001);
  $("frame-label").textContent = `FRAME ${index}`;
  const frame = observationFrame(index);
  const objects = (frame?.objects || []).filter((obj) => selectedTrack(obj.track_id));
  const playbackWidth = video.videoWidth || state.video.width;
  const playbackHeight = video.videoHeight || state.video.height;
  const scale = Math.min(rect.width / playbackWidth, rect.height / playbackHeight);
  const offsetX = (rect.width - playbackWidth * scale) / 2;
  const offsetY = (rect.height - playbackHeight * scale) / 2;
  ctx.lineWidth = 1.7;
  for (const obj of objects) {
    const colour = trackColor(obj.track_id);
    const track = trackInfo(obj.track_id);
    const [x1,y1,x2,y2] = obj.bbox;
    const x = offsetX + x1 * scale;
    const y = offsetY + y1 * scale;
    const w = (x2-x1)*scale;
    const h = (y2-y1)*scale;
    ctx.strokeStyle = colour;
    if ($("show-boxes").checked) ctx.strokeRect(x, y, w, h);
    const labels = [];
    if ($("show-boxes").checked) labels.push(track?.name || obj.track_id.slice(0,8));
    if ($("show-actions").checked) labels.push(actionText(obj));
    if (labels.length) {
      const label = labels.join(" / ");
      ctx.font = "500 11px Segoe UI, Arial, sans-serif";
      const labelWidth = Math.min(rect.width - 12, ctx.measureText(label).width + 14);
      const labelX = Math.max(6, Math.min(x, rect.width-labelWidth-6));
      const labelY = Math.max(31, y-23);
      ctx.fillStyle = colour;
      ctx.fillRect(labelX, labelY, labelWidth, 21);
      ctx.save();ctx.beginPath();ctx.rect(labelX+5,labelY,labelWidth-9,21);ctx.clip();
      ctx.fillStyle = "#1e352b";ctx.fillText(label, labelX+7, labelY+14);ctx.restore();
    }
  }
  if (index !== state.frameIndex || force) {
    state.frameIndex = index;
    $("visible-count").textContent = objects.length;
    $("live-observations").innerHTML = objects.length ? objects.map((obj) => `<article class="chimp-observation"><header><span><i class="track-dot" style="background:${trackColor(obj.track_id)}"></i>${escapeHTML(trackInfo(obj.track_id)?.name || obj.track_id.slice(0,8))}</span><small>${obj.score === null || obj.score === undefined ? "labelled" : `det. ${Math.round(obj.score*100)}%`}</small></header><p title="${obj.action_source_frame == null ? "" : `Behaviour prediction from frame ${obj.action_source_frame}${obj.action_carried_forward ? "; retained until the next classifier update" : ""}`}">${escapeHTML(actionText(obj))}</p></article>`).join("") : `<div class="quiet-empty">${state.result ? "No model detections recorded on this frame." : "No predictions yet. Select a connected model to analyse this video."}</div>`;
  }
  document.querySelectorAll(".timeline-cursor").forEach((node) => node.style.left = `${Math.min(100, video.currentTime/state.video.duration*100)}%`);
}

function renderInsights() {
  if (!state.result) return;
  const tracks = state.tracks.filter((t) => selectedTrack(t.id));
  const frames = state.result.frames;
  const duration = state.video.duration;
  const presentActions = new Set();
  const axis = [0,.25,.5,.75,1].map((part) => `<span>${time(part*duration)}</span>`).join("");
  $("timeline").innerHTML = `<div class="timeline-axis">${axis}</div>` + tracks.map((track) => {
    const marks = frames.flatMap((f) => {
      const obj = f.objects.find((o) => o.track_id === track.id);
      if (!obj) return [];
      const name = obj.actions[0]?.name;
      obj.actions.forEach((a) => presentActions.add(a.name));
      const start = f.time / duration * 100;
      // Width is the observed support, not the interval until the next sample.
      const width = ((f.end_frame-f.frame_index)/state.video.fps)/duration*100;
      const colour = name ? actionColor(name) : "#c5ccc2";
      return `<button class="timeline-mark" data-frame="${f.frame_index}" style="left:${start}%;width:${width}%;background:${colour}" aria-label="${escapeHTML(`${track.name}, frame ${f.frame_index}, ${obj.actions.map((a) => a.name).join(", ") || "no label"}`)}" title="${escapeHTML(`${time(f.time,true)} · frame ${f.frame_index} · ${obj.actions.map((a) => a.name).join(", ") || "No action label"}`)}"></button>`;
    }).join("");
    return `<div class="timeline-row"><span class="timeline-name"><i class="track-dot" style="background:${trackColor(track.id)}"></i>${escapeHTML(track.name)}</span><div class="timeline-track">${marks}<i class="timeline-cursor"></i></div></div>`;
  }).join("");
  $("timeline-legend").innerHTML = [...presentActions].map((name) => `<span class="legend-item"><i style="background:${actionColor(name)}"></i>${escapeHTML(name)}</span>`).join("") + '<span class="legend-item">Colour = first label; inspect a frame for all labels.</span>';
  const denominator = tracks.reduce((n,t) => n+t.observations, 0);
  const actions = new Map();
  tracks.forEach((t) => Object.entries(t.actions).forEach(([name, values]) => actions.set(name,(actions.get(name)||0)+values.observations)));
  $("distribution").innerHTML = [...actions.entries()].sort((a,b) => b[1]-a[1]).slice(0,8).map(([name,count]) => {
    const percent = denominator ? count/denominator*100 : 0;
    return `<div class="distribution-row"><div><span>${escapeHTML(name)}</span><strong>${percent.toFixed(1)}%</strong></div><div class="bar-track"><span style="width:${percent}%;background:${actionColor(name)}"></span></div></div>`;
  }).join("") || '<div class="quiet-empty">No action labels for these observations.</div>';
  $("track-table").innerHTML = tracks.map((t) => `<tr><td><div class="track-name"><i class="track-dot" style="background:${trackColor(t.id)}"></i><div>${escapeHTML(t.name)}<span class="track-id" title="${escapeHTML(t.id)}">${escapeHTML(t.id.slice(0,12))}</span></div></div></td><td><div class="action-chips">${Object.entries(t.actions).map(([name,v]) => `<span class="action-chip">${escapeHTML(name)}<small>≈${v.estimated_seconds.toFixed(1)}s</small></span>`).join("") || '<span class="track-id">No action label</span>'}</div></td><td>${t.observations}</td><td>≈ ${t.estimated_visible_seconds.toFixed(1)}s</td><td><button class="icon-button inspect-track" data-track="${escapeHTML(t.id)}" aria-label="Inspect ${escapeHTML(t.name)}">${icon("focus")}</button></td></tr>`).join("") || '<tr><td colspan="5" class="quiet-empty">No tracks in this result.</td></tr>';
  drawOverlay(true);
}

function seekToFrame(frame) {
  if (!state.video) return;
  $("video").pause();
  $("video").currentTime = Math.min(state.video.duration, (frame + .01) / state.video.fps);
}
function stepEvidence(direction) {
  if (!state.result) return;
  const current = Math.floor($("video").currentTime * state.video.fps + .001);
  const frames = state.result.frames.filter((f) => f.objects.some((o) => selectedTrack(o.track_id)));
  const next = direction > 0 ? frames.find((f) => f.frame_index > current) : frames.findLast((f) => f.frame_index < current);
  if (next) seekToFrame(next.frame_index);
  else toast(direction > 0 ? "Last observed frame reached." : "First observed frame reached.");
}
async function loadDemo() {
  if (state.busy) return;
  state.busy = true;
  $("play-button").disabled = true;
  updateModelState();
  try {
    const result = await api("/api/demo");
    setVideo(result.video);
    setResult(result, "demo");
    const seek = () => seekToFrame(result.frames[Math.min(20,result.frames.length-1)]?.frame_index || 0);
    $("video").addEventListener("loadedmetadata", seek, {once:true});
    if ($("video").readyState >= 1) seek();
    localStorage.removeItem("canopy-active-run");
  } catch (error) { message(error.message, true); }
  finally {state.busy=false;updateModelState();if($("video").readyState>=2)$("play-button").disabled=false;}
}

async function uploadVideo(file) {
  if (!file || state.busy) return;
  if (!/\.(mp4|mov|webm|m4v)$/i.test(file.name)) return toast("Please choose an MP4, MOV, WebM or M4V video.");
  if (file.size > state.config.max_upload_mb*1024*1024) return toast(`Choose a video smaller than ${state.config.max_upload_mb} MB.`);
  state.busy = true;
  updateModelState();
  $("progress-panel").hidden = false;
  message("");
  try {
    const metadata = await new Promise((resolve,reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/videos");
      xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
      xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
      xhr.upload.onprogress = (event) => {
        const percent = event.lengthComputable ? Math.round(event.loaded/event.total*100) : 0;
        $("progress").value = percent;
        $("progress-label").textContent = `${percent}%`;
        $("progress-message").textContent = percent === 100 ? "Checking video readability…" : "Uploading your video…";
      };
      xhr.onload = () => {
        let payload;
        try { payload = JSON.parse(xhr.responseText); } catch { return reject(new Error("The upload could not be processed.")); }
        xhr.status === 201 ? resolve(payload) : reject(new Error(payload.detail || "Upload failed."));
      };
      xhr.onerror = () => reject(new Error("Connection lost. Check that the dashboard server is running."));
      xhr.send(file);
    });
    clearResult();setVideo(metadata);
    $("overlay-kind").textContent = "SOURCE VIDEO";
    const {detector, classifier} = selectedModels();
    message(detector?.ready && classifier?.ready ? "Video ready. Run your selected detector and classifier to begin analysis." : "Video uploaded and ready to preview. Connect your detector and classifier in Model setup to analyse it.");
    localStorage.removeItem("canopy-active-run");
    toast("Video uploaded successfully.");
  } catch (error) { message(error.message, true); }
  finally { state.busy = false;$("progress-panel").hidden = true;$("video-file").value = "";updateModelState(); }
}

async function refreshRuns() {
  const runs = await api("/api/runs");
  $("run-count").textContent = runs.length;
  $("runs-list").innerHTML = runs.length ? runs.map((run) => `<div class="run-row"><div><strong>${escapeHTML(run.filename)}</strong><p>${escapeHTML(run.model_name)} · ${escapeHTML(run.status)}</p></div>${run.status === "completed" ? `<button class="button secondary reopen-run" data-run="${run.id}">Open</button>` : `<span class="badge neutral">${escapeHTML(run.status)}</span>`}</div>`).join("") : '<div class="quiet-empty">Your completed model runs will appear here.<br>The annotation demo is separate from model runs.</div>';
}
async function monitorJob(id) {
  state.busy = true;state.jobId = id;updateModelState();
  $("progress-panel").hidden = false;
  try {
    while (true) {
      const job = await api(`/api/runs/${id}`);
      $("progress").value = job.progress;
      $("progress-label").textContent = `${job.progress}%`;
      $("progress-message").textContent = job.message;
      if (job.status === "completed") {
        const result = await api(`/api/runs/${id}/result`);
        setResult(result,id);localStorage.setItem("canopy-active-run",id);
        toast("Analysis complete. Explore the video and behaviour insights.");break;
      }
      if (["failed","interrupted"].includes(job.status)) throw new Error(job.message);
      await new Promise((resolve) => setTimeout(resolve,1000));
    }
  } catch (error) { message(error.message,true); }
  finally {state.busy=false;state.jobId=null;$("progress-panel").hidden=true;updateModelState();await refreshRuns();}
}
async function runAnalysis() {
  if (!state.video || state.busy) return;
  try {
    message("");
    const job = await api("/api/runs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({video_id:state.video.id,detector_id:$("detector-select").value,classifier_id:$("classifier-select").value})});
    await monitorJob(job.id);
  } catch(error) {message(error.message,true);}
}

function showModels() {
  $("model-cards").innerHTML = [["Detectors",state.config.detectors],["Classifiers",state.config.classifiers]].map(([label,models]) => `<section class="model-group"><h3>${label}</h3>${models.map((model) => `<article class="model-card"><header><h3>${escapeHTML(model.name)}</h3><span class="badge ${model.ready ? "ready" : "neutral"}">${escapeHTML(model.status)}</span></header><p>${escapeHTML(model.description)}</p></article>`).join("")}</section>`).join("");
  $("models-dialog").showModal();
}

$("load-demo").addEventListener("click",loadDemo);
["upload-button","empty-upload"].forEach((id) => $(id).addEventListener("click",() => $("video-file").click()));
$("video-file").addEventListener("change",(event) => uploadVideo(event.target.files[0]));
$("run-button").addEventListener("click",runAnalysis);
["detector-select","classifier-select"].forEach((id) => $(id).addEventListener("change",() => {
  updateModelState();
  const {detector, classifier} = selectedModels();
  const unavailable = [detector, classifier].filter((m) => m && !m.ready).map((m) => m.name);
  const resultNote = state.result ? `Results currently shown: ${state.result.model_name}. ` : "";
  message(unavailable.length ? `${resultNote}${unavailable.join(" and ")} awaiting integration. Open Model setup to connect them.` : state.result ? `${resultNote}Run analysis to apply the selected detector and classifier.` : "");
}));
["open-models","model-details"].forEach((id) => $(id).addEventListener("click",showModels));
$("open-runs").addEventListener("click",async () => {try {await refreshRuns();$("runs-dialog").showModal();}catch(error){message(error.message,true);}});
document.querySelectorAll(".close-dialog").forEach((button) => button.addEventListener("click",() => button.closest("dialog").close()));
document.querySelectorAll("dialog").forEach((dialog) => dialog.addEventListener("click",(event) => {if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}}));
$("runs-list").addEventListener("click",async (event) => {
  const button = event.target.closest(".reopen-run");
  if (!button || state.busy) return;
  try {
    const result=await api(`/api/runs/${button.dataset.run}/result`);setResult(result,button.dataset.run);$("runs-dialog").close();localStorage.setItem("canopy-active-run",button.dataset.run);
  }catch(error){message(error.message,true);}
});
$("export-button").addEventListener("click",() => {if(state.resultId)window.location.href=`/api/export/${state.resultId}`;});
function togglePlay() {if(!state.video)return;if($("video").paused)$("video").play().catch(() => message("Your browser cannot play this video codec. Try an H.264 MP4.",true));else $("video").pause();}
$("play-button").addEventListener("click",togglePlay);
$("video").addEventListener("click",togglePlay);
$("video").addEventListener("play",() => {$("play-button").innerHTML=icon("pause");$("play-button").setAttribute("aria-label","Pause video");});
$("video").addEventListener("pause",() => {$("play-button").innerHTML=icon("play");$("play-button").setAttribute("aria-label","Play video");});
$("video").addEventListener("error",() => {if(state.video)message("The browser cannot play this codec. Your source is preserved; try an H.264 MP4 for preview.",true);});
$("seek").addEventListener("input",() => $("video").currentTime=Number($("seek").value));
$("playback-speed").addEventListener("change",() => $("video").playbackRate=Number($("playback-speed").value));
$("fullscreen").addEventListener("click",() => {if(document.fullscreenElement)document.exitFullscreen();else $("video-stage").requestFullscreen?.().catch(() => toast("Fullscreen is unavailable in this browser."));});
$("previous-frame").addEventListener("click",() => stepEvidence(-1));
$("next-frame").addEventListener("click",() => stepEvidence(1));
["show-boxes","show-actions"].forEach((id) => $(id).addEventListener("change",() => drawOverlay(true)));
$("track-filter").addEventListener("change",renderInsights);
$("timeline").addEventListener("click",(event) => {const button=event.target.closest(".timeline-mark");if(button)seekToFrame(Number(button.dataset.frame));});
$("track-table").addEventListener("click",(event) => {const button=event.target.closest(".inspect-track");if(!button)return;$("track-filter").value=button.dataset.track;renderInsights();const frame=state.result.frames.find((f)=>f.objects.some((o)=>o.track_id===button.dataset.track));if(frame)seekToFrame(frame.frame_index);$("video-stage").scrollIntoView({behavior:"smooth",block:"center"});});
$("video").addEventListener("timeupdate",() => {$("current-time").textContent=time($("video").currentTime);$("seek").value=$("video").currentTime;if(!hasVideoFrameCallback)drawOverlay();});
$("video").addEventListener("seeked",() => drawOverlay(true));
$("video").addEventListener("loadeddata",() => {$("play-button").disabled=false;drawOverlay(true);});
if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  hasVideoFrameCallback=true;
  const onFrame=(_,metadata)=>{drawOverlay(false,metadata.mediaTime);$("video").requestVideoFrameCallback(onFrame);};
  $("video").requestVideoFrameCallback(onFrame);
}
new ResizeObserver(() => drawOverlay(true)).observe($("video-stage"));
$("video-stage").addEventListener("dragenter",(event) => {event.preventDefault();dragDepth++;if(!state.busy)$("drop-overlay").hidden=false;});
$("video-stage").addEventListener("dragover",(event) => event.preventDefault());
$("video-stage").addEventListener("dragleave",() => {dragDepth--;if(dragDepth<=0)$("drop-overlay").hidden=true;});
$("video-stage").addEventListener("drop",(event) => {event.preventDefault();dragDepth=0;$("drop-overlay").hidden=true;uploadVideo(event.dataTransfer.files[0]);});
window.addEventListener("dragover",(event) => event.preventDefault());
window.addEventListener("drop",(event) => event.preventDefault());

async function initialize() {
  try {
    state.config=await api("/api/config");
    for (const [id,models] of [["detector-select",state.config.detectors],["classifier-select",state.config.classifiers]]) {
      $(id).innerHTML = models.map((m) => `<option value="${escapeHTML(m.id)}">${escapeHTML(m.name)}</option>`).join("");
    }
    $("upload-limit").textContent=state.config.max_upload_mb;
    updateModelState();await refreshRuns();
    const jobs=await api("/api/runs");
    const running=jobs.find((job)=>["queued","running"].includes(job.status));
    if(running){setVideo(await apiVideoFromRun(running));await monitorJob(running.id);return;}
    const saved=localStorage.getItem("canopy-active-run");
    if(saved){try{const result=await api(`/api/runs/${saved}/result`);setResult(result,saved);return;}catch{localStorage.removeItem("canopy-active-run");}}
    const lastVideo=localStorage.getItem("canopy-active-video");
    if(lastVideo && lastVideo!=="demo"){
      try{clearResult();setVideo(await api(`/api/videos/${lastVideo}`));updateModelState();message("Your uploaded video has been restored. Select a connected detector and classifier to analyse it.");return;}
      catch{localStorage.removeItem("canopy-active-video");}
    }
    if(state.config.demo_available)await loadDemo();
  }catch(error){message(`Could not connect to the dashboard. ${error.message} Start it with python UI/app.py.`,true);}
}
async function apiVideoFromRun(job) {
  // Metadata is available for resumed work without exposing arbitrary local paths.
  return api(`/api/videos/${job.video_id}`);
}
initialize();
