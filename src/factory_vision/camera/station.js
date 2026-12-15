"use strict";

const {t, locale, message: localizeText, decimal} = stationLanguage;

const source = document.getElementById("source");
const device = document.getElementById("device");
const video = document.getElementById("video");
const fileVideo = document.getElementById("file-video");
const preview = document.getElementById("preview");
const empty = document.getElementById("empty");
const start = document.getElementById("start");
const background = document.getElementById("background");
const capture = document.getElementById("capture");
const status = document.getElementById("status");
const category = document.getElementById("category");
const originalMvtec = document.getElementById("original-mvtec");
const bottleAlignment = document.getElementById("bottle-alignment");
const inspectionMode = document.getElementById("inspection-mode");
const beltDirection = document.getElementById("belt-direction");
const beltProducts = document.getElementById("belt-products");
const framePolicy = document.getElementById("frame-policy");
const glareSelection = document.getElementById("glare-selection");
const foregroundScore = document.getElementById("foreground-score");
const stationOptions = [source, category, inspectionMode, beltDirection, framePolicy, foregroundScore, originalMvtec, glareSelection, bottleAlignment];
const stationOptionsKey = "factory-vision-camera-options";
const evidencePanel = document.getElementById("belt-evidence");
const evidenceStatus = document.getElementById("evidence-status");
const evidenceTable = document.getElementById("evidence-table");
const evidenceCompare = document.getElementById("compare-evidence");
const selectionReasons = {
  first: "İlk uygun kare", candidate_limit: "Aday kare sınırı", wait_limit: "Bekleme sınırı",
  deadline: "Ayırma süresi daraldı", left_view: "Ürün görünümü kayboldu", stopped: "İnceleme durduruldu",
};
const frameIssues = {
  frame_quality_insufficient: "Kare yeterince net olmadığı için puanlanmadı.",
  frame_glare_excessive: "Metal yüzeyde yoğun parlama olduğu için kare puanlanmadı.",
  frame_not_isolated: "Ürün tam ve ayrı görünmediği için puanlanmadı.",
  frame_no_product: "Fotoğrafta maske oluşturulabilecek bir ürün bulunamadı.",
  bottle_rim_not_visible: "Şişe ağzı bütünüyle ve yeterince net görünmediği için kare puanlanmadı.",
};
const imageFile = document.getElementById("image-file");
const historyStatus = document.getElementById("history-status");
const thresholdForm = document.getElementById("threshold-form");
const thresholdFields = document.getElementById("threshold-fields");
const thresholdTau = document.getElementById("threshold-tau");
const thresholdDelta = document.getElementById("threshold-delta");
const thresholdReset = document.getElementById("threshold-reset");
const thresholdStatus = document.getElementById("threshold-status");
const labels = {
  bottle: "Bottle", metal_nut: "Metal Nut", hazelnut: "Hazelnut",
  mac_camera: "iPhone / Mac", android: "Android", industrial: "Area-scan", file: "Dosya", video: "Video dosyası",
  below_threshold: "Eşiğin altında", at_or_above_threshold: "Eşikte veya üzerinde",
  uncertain: "Belirsizlik aralığında", deadline_missed: "Süre aşıldı", input_error: "Girdi veya model hatası",
};
let numbers = new Intl.NumberFormat(locale(), {maximumFractionDigits: 3});
let thresholdNumbers = new Intl.NumberFormat(locale(), {maximumSignificantDigits: 7});

let config;
let stream;
let previewUrl;
let previewRequest;
let previewTimer;
let fileVideoUrl;
let generation = 0;
let saving = false;
let liveRun;
let livePending = false;
let learningBackground = false;
let backgroundReference;
let thresholdSettings;
let updatingThreshold = false;
let evidenceId;
let evidenceData;
let evidenceTimer;
let evidenceComparison;
let inspectionHistory;
let selectedInspection;
let trackedProducts = [];

function canChooseBottleAlignment() {
  return category.value === "bottle" && !originalMvtec.checked && Boolean(config?.unaligned_camera);
}

function modelProfile() {
  if (originalMvtec.checked) return "original_mvtec";
  return canChooseBottleAlignment() && !bottleAlignment.checked ? "configured_unaligned" : "configured";
}

function activeModel() {
  const profile = modelProfile();
  if (profile === "original_mvtec") return config?.original_mvtec;
  return profile === "configured_unaligned" ? config.unaligned_camera : config;
}

function usesOptionalForeground() {
  const model = activeModel();
  return model?.foreground_scoring && !(category.value === "bottle" && model.aligned_bottle);
}

function saveStationOptions() {
  const values = Object.fromEntries(stationOptions.map(control =>
    [control.id, control.type === "checkbox" ? control.checked : control.value]));
  try { sessionStorage.setItem(stationOptionsKey, JSON.stringify(values)); } catch { /* Storage may be blocked. */ }
}

function restoreStationOptions() {
  try {
    const values = JSON.parse(sessionStorage.getItem(stationOptionsKey) || "{}");
    for (const control of stationOptions) {
      const value = values[control.id];
      if (control.type === "checkbox") {
        if (typeof value === "boolean") control.checked = value;
      }
      else if (Array.from(control.options).some(option => !option.disabled && option.value === value)) control.value = value;
    }
  } catch { /* Ignore invalid or unavailable storage. */ }
}

function number(value) {
  return value === null ? "—" : numbers.format(value);
}

function thresholdNumber(value) {
  if (value === null) return "—";
  const numeric = Number(value);
  return Number.isFinite(numeric) && (numeric === 0 || Math.abs(numeric) < 1e6)
    ? thresholdNumbers.format(numeric)
    : decimal(value);
}

function hardwareTrigger() {
  return source.value === "industrial" && config?.industrial_trigger === "hardware";
}

function isVideoFile() {
  const file = imageFile.files[0];
  return Boolean(file && (file.type.startsWith("video/") || /\.(mp4|mov|webm)$/i.test(file.name)));
}

function stopPreview() {
  backgroundReference = null;
  generation++;
  clearTimeout(previewTimer);
  previewRequest?.abort();
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  video.hidden = true;
  if (fileVideoUrl) {
    fileVideo.removeAttribute("src");
    fileVideo.load();
    URL.revokeObjectURL(fileVideoUrl);
    fileVideoUrl = null;
  }
  fileVideo.hidden = true;
  clearFrame();
  empty.hidden = false;
}

function clearFrame() {
  preview.hidden = true;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
}

function showFrame(url, alt) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = url;
  preview.src = url;
  preview.alt = alt;
  empty.hidden = true;
  preview.hidden = false;
}

function updateControls() {
  const hardware = hardwareTrigger();
  const fromFile = source.value === "file";
  const fromVideo = fromFile && isVideoFile();
  const canTrack = !hardware && (!fromFile || fromVideo);
  const busy = saving || livePending || Boolean(liveRun) || learningBackground;
  document.getElementById("inspection-mode-row").hidden = !canTrack;
  document.getElementById("belt-direction-row").hidden = !canTrack || inspectionMode.value !== "belt";
  document.getElementById("capture-settings-row").hidden = !canTrack;
  inspectionMode.disabled = beltDirection.disabled = busy;
  framePolicy.disabled = busy;
  glareSelection.disabled = busy;
  document.getElementById("glare-row").hidden = !canTrack || category.value !== "metal_nut" || framePolicy.value === "first";
  originalMvtec.disabled = busy || updatingThreshold || !config?.original_mvtec;
  document.getElementById("bottle-alignment-row").hidden = !canChooseBottleAlignment();
  bottleAlignment.disabled = busy || updatingThreshold || !canChooseBottleAlignment();
  foregroundScore.disabled = busy || !usesOptionalForeground();
  document.getElementById("foreground-row").hidden = hardware || !usesOptionalForeground();
  start.hidden = fromFile || hardware;
  start.disabled = !config || busy;
  background.hidden = fromFile || hardware;
  background.disabled = !config || busy || (source.value === "iphone" && !video.videoWidth);
  background.textContent = backgroundReference ? t("Boş kadrajı yeniden kaydet") : t("Boş kadrajı kaydet");
  const videoUnavailable = fromVideo && (!config?.video_upload || fileVideo.readyState < 2
    || !Number.isFinite(fileVideo.duration) || Boolean(fileVideo.error));
  capture.disabled = !liveRun && (!config || busy || updatingThreshold || videoUnavailable
    || (fromFile && !imageFile.files.length));
  source.disabled = busy;
  device.disabled = busy;
  category.disabled = busy || updatingThreshold;
  imageFile.disabled = busy;
  capture.classList.toggle("stop", Boolean(liveRun));
  capture.textContent = liveRun ? t("Durdur") : fromVideo ? t("Videoyu incele")
    : fromFile ? t("Ürünü incele") : t("İncelemeye başla");
}

function changeSource() {
  stopPreview();
  document.getElementById("device-row").hidden = source.value !== "iphone" || !device.options.length;
  document.getElementById("file-row").hidden = source.value !== "file";
  localizeText(empty, () => hardwareTrigger()
    ? t("İncelemeye başla, ardından ürünü sensörden geçir.")
    : t("Önizlemeyi açarak görüntüyü kontrol et."));
  localizeText(status, () => hardwareTrigger()
    ? t("Kamera tetik girişinden bir kare bekleyecek.")
    : t("Kamera kaynağı seçildi."));
  if (source.value === "file") showFile();
  updateControls();
}

function showFile() {
  stopPreview();
  localizeText(empty, () => t("İncelemek için bir fotoğraf veya video seç."));
  const file = imageFile.files[0];
  if (isVideoFile()) {
    fileVideoUrl = URL.createObjectURL(file);
    fileVideo.src = fileVideoUrl;
    fileVideo.hidden = false;
    empty.hidden = true;
    localizeText(status, () => config?.video_upload ? file.name
      : t("Bu terminal eski sunucuyu çalıştırıyor. Sunucuyu durdurup güncel projeden yeniden başlat."));
  } else if (file) {
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.alt = t("İncelenecek görüntü dosyası");
    preview.hidden = false;
    empty.hidden = true;
    localizeText(status, () => file.name);
  }
  updateControls();
}

async function expectOk(response) {
  if (!response.ok) {
    const body = await response.json();
    throw new Error(body.error || "İstek tamamlanamadı.");
  }
  return response;
}

function showThresholds({updateValues = true} = {}) {
  const setting = thresholdSettings?.categories[category.value];
  document.getElementById("active-threshold").textContent = setting ? thresholdNumber(setting.tau) : "";
  document.getElementById("threshold-context").textContent = setting
    ? `${t(labels[category.value])} · ${setting.custom ? t("Özel ayar") : t("Model kalibrasyonu")}`
    : t("Eşik ayarı için kategoriye ait bir model yüklenmeli.");
  thresholdFields.disabled = !setting || updatingThreshold;
  thresholdReset.disabled = !setting?.custom;
  if (updateValues) {
    thresholdTau.value = setting ? decimal(setting.tau) : "";
    thresholdDelta.value = setting ? decimal(setting.delta) : "";
  }
  document.getElementById("threshold-range").textContent = setting
    ? t("Etkin REVIEW aralığı {min} – {max}", {
      min: thresholdNumber(setting.review_min), max: thresholdNumber(setting.review_max),
    })
    : "";
}

async function loadThresholds() {
  thresholdSettings = null;
  updatingThreshold = true;
  showThresholds();
  updateControls();
  try {
    const reply = await expectOk(await fetch(`/api/thresholds?model_profile=${modelProfile()}`));
    thresholdSettings = await reply.json();
  } catch (error) {
    localizeText(thresholdStatus, () => t("Eşikler yüklenemedi. {error}", {error: t(error.message)}));
  } finally {
    updatingThreshold = false;
    showThresholds();
    updateControls();
  }
}

async function changeThreshold(reset) {
  if (!thresholdSettings?.model_id || updatingThreshold) return;
  const selected = category.value;
  const payload = {model_id: thresholdSettings.model_id, category: selected};
  if (reset) payload.reset = true;
  else {
    payload.tau = thresholdTau.value;
    payload.delta = thresholdDelta.value;
  }
  updatingThreshold = true;
  thresholdFields.disabled = true;
  updateControls();
  localizeText(thresholdStatus, () => t("Eşik ayarı kaydediliyor…"));
  try {
    const response = await expectOk(await fetch(`/api/thresholds?model_profile=${modelProfile()}`, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    }));
    thresholdSettings = await response.json();
    localizeText(thresholdStatus, () => reset
      ? t("{category} model kalibrasyonuna döndü.", {category: t(labels[selected])})
      : t("{category} için eşik ayarı kaydedildi.", {category: t(labels[selected])}));
    showThresholds();
  } catch (error) {
    localizeText(thresholdStatus, () => t(error.message));
  } finally {
    updatingThreshold = false;
    thresholdFields.disabled = !thresholdSettings?.categories[category.value];
    updateControls();
  }
}

async function showNetworkFrame(ticket, selected) {
  previewRequest = new AbortController();
  try {
    const response = await expectOk(await fetch(`/api/preview/${selected}`, {signal: previewRequest.signal}));
    const frame = await response.blob();
    if (ticket !== generation) return;
    if (!saving && preview.hidden) localizeText(status, () => t("Canlı önizleme açık."));
    showFrame(URL.createObjectURL(frame), t("Kamera önizlemesi"));
    previewTimer = setTimeout(() => showNetworkFrame(ticket, selected), 400);
  } catch (error) {
    if (ticket === generation) localizeText(status, () => t(error.message));
  }
}

async function showMacCamera(ticket) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Bu tarayıcı yerel kamera erişimini desteklemiyor.");
  }
  const selected = device.value;
  const settings = selected ? {deviceId: {exact: selected}} : true;
  const incoming = await navigator.mediaDevices.getUserMedia({video: settings, audio: false});
  if (ticket !== generation) {
    incoming.getTracks().forEach(track => track.stop());
    return;
  }
  stream = incoming;
  const track = stream.getVideoTracks()[0];
  track.addEventListener("ended", () => {
    if (ticket !== generation) return;
    stopLive();
    stopPreview();
    localizeText(status, () => t("Kamera bağlantısı kesildi."));
    updateControls();
  }, {once: true});
  video.srcObject = stream;
  await video.play();
  if (ticket !== generation) return;
  const current = track.getSettings().deviceId;
  const devices = await navigator.mediaDevices.enumerateDevices();
  if (ticket !== generation) return;
  device.replaceChildren(...devices.filter(item => item.kind === "videoinput").map(
    (item, index) => new Option(item.label || t("Kamera {index}", {index: index + 1}), item.deviceId)
  ));
  if (current) device.value = current;
  document.getElementById("device-row").hidden = !device.options.length;
  video.hidden = false;
  empty.hidden = true;
  localizeText(status, () => t("Canlı önizleme açık. iPhone kullanıyorsan listeden telefonunu seç."));
  updateControls();
}

async function openPreview() {
  stopPreview();
  const ticket = generation;
  localizeText(status, () => t("Kamera açılıyor…"));
  updateControls();
  try {
    if (source.value === "iphone") await showMacCamera(ticket);
    else await showNetworkFrame(ticket, source.value);
  } catch (error) {
    if (ticket === generation) {
      stopPreview();
      localizeText(status, () => t("Kamera açılamadı. {error}", {error: t(error.message)}));
      updateControls();
    }
  }
}

function encodeFrame(media = video, maxSide = Infinity) {
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, maxSide / Math.max(media.videoWidth, media.videoHeight));
  canvas.width = Math.round(media.videoWidth * scale);
  canvas.height = Math.round(media.videoHeight * scale);
  canvas.getContext("2d").drawImage(media, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob(
    blob => blob ? resolve(blob) : reject(new Error("Kamera karesi alınamadı.")),
    "image/jpeg",
    0.95
  ));
}

async function learnBackground() {
  learningBackground = true;
  updateControls();
  localizeText(status, () => t("Boş kadraj kaydediliyor…"));
  const ticket = generation;
  try {
    const request = {method: "POST"};
    if (source.value === "iphone") request.body = await encodeFrame();
    const query = new URLSearchParams({category: category.value, live: "reference"});
    const reply = await expectOk(await fetch(`/api/capture/${source.value}?${query}`, request));
    const {reference} = await reply.json();
    if (generation !== ticket) return;
    backgroundReference = reference;
    localizeText(status, () => t("Boş kadraj kaydedildi. İncelemeyi başlatıp ürünü göster."));
  } catch (error) {
    if (generation === ticket) localizeText(status, () => t(error.message));
  } finally {
    learningBackground = false;
    updateControls();
  }
}

async function saveFrame() {
  saving = true;
  updateControls();
  localizeText(status, () => t("Ürün inceleniyor…"));
  try {
    const query = new URLSearchParams({category: category.value, model_profile: modelProfile(),
      foreground: usesOptionalForeground() && foregroundScore.checked ? "1" : "0"});
    const response = await expectOk(await fetch(
      `/api/capture/file?${query}`,
      {method: "POST", body: imageFile.files[0]},
    ));
    const frame = await response.json();
    localizeText(status, () => t("İnceleme kaydı tamamlandı."));
    await refreshResults(frame.product_id);
  } catch (error) {
    localizeText(status, () => t(error.message));
    await refreshResults();
  } finally {
    saving = false;
    updateControls();
  }
}

function cancelLivePoll(run) {
  clearTimeout(run.timer);
  if (run.videoCallback != null) video.cancelVideoFrameCallback(run.videoCallback);
  run.videoCallback = null;
}

function scheduleLivePoll(run, delay, preferNewFrame) {
  const poll = () => {
    cancelLivePoll(run);
    if (liveRun === run) inspectLive(run);
  };
  if (preferNewFrame && video.requestVideoFrameCallback) {
    if (video.currentTime !== run.lastFrameTime) {
      run.timer = setTimeout(poll, 0);
      return;
    }
    run.videoCallback = video.requestVideoFrameCallback(poll);
  }
  // Poll normally if the video stalls, so the server's timed result still appears.
  run.timer = setTimeout(poll, delay);
}

function stopLive(message) {
  if (!liveRun) return;
  const run = liveRun;
  cancelLivePoll(run);
  run.seekController?.abort();
  liveRun = null;
  trackedProducts = [];
  beltProducts.replaceChildren();
  beltProducts.hidden = true;
  if (run.source !== "video") clearFrame();
  empty.hidden = Boolean(stream || fileVideoUrl);
  localizeText(status, () => t(message || (run.source === "video" ? "Video incelemesi durduruldu."
    : "Canlı inceleme durduruldu.")));
  if (run.tracked && !livePending) finishBelt(run);
  updateControls();
}

async function finishBelt(run) {
  livePending = true;
  updateControls();
  try {
    const reply = await expectOk(await fetch(`/api/belt/${run.id}/finish`, {method: "POST"}));
    const {new_ids: ids} = await reply.json();
    await refreshResults(ids.at(-1) || run.focusId);
  } catch (error) {
    localizeText(status, () => t("Bant kaydı kapatılamadı. {error}", {error: t(error.message)}));
  } finally {
    livePending = false;
    updateControls();
  }
}

function seekVideo(time, signal) {
  if (!fileVideo.seeking && Math.abs(fileVideo.currentTime - time) < .001) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timeout);
      fileVideo.removeEventListener("seeked", done);
      fileVideo.removeEventListener("error", error);
      signal.removeEventListener("abort", done);
    };
    const done = () => { cleanup(); resolve(); };
    const error = () => { cleanup(); reject(new Error("Video karesi okunamadı.")); };
    const timeout = setTimeout(error, 5000);
    fileVideo.addEventListener("seeked", done, {once: true});
    fileVideo.addEventListener("error", error, {once: true});
    signal.addEventListener("abort", done, {once: true});
    fileVideo.currentTime = time;
  });
}

async function inspectLive(run) {
  livePending = true;
  let delay = run.hardware ? 0 : 65;
  let preferNewFrame = false;
  try {
    const request = {method: "POST"};
    if (run.source === "iphone") {
      if (!stream || !video.videoWidth) await openPreview();
      if (liveRun !== run) return;
      if (!stream || !video.videoWidth) {
        const message = status.textContent;
        stopLive();
        localizeText(status, () => message);
        return;
      }
      run.lastFrameTime = video.currentTime;
      request.body = await encodeFrame();
    } else if (run.source === "video") {
      // Advance through the file in media time so processing delays do not skip later products.
      const time = run.frame / 30;
      if (time >= fileVideo.duration) {
        stopLive("Video incelemesi tamamlandı.");
        return;
      }
      await seekVideo(time, run.seekController.signal);
      if (liveRun !== run) return;
      request.body = await encodeFrame(fileVideo, 1280);
      delay = 0;
    }
    if (liveRun !== run) return;
    const query = new URLSearchParams({category: run.category, live: run.present ? "ongoing" : "new",
      model_profile: run.modelProfile});
    if (run.tracked) {
      query.set("live", "belt");
      query.set("run", run.id);
      query.set("direction", run.direction);
      query.set("frame", run.frame);
      query.set("policy", run.policy);
      query.set("foreground", run.foreground ? "1" : "0");
      query.set("glare", run.glare ? "1" : "0");
      if (run.source === "video") query.set("video_time_us", Math.round(run.frame * 1_000_000 / 30));
    }
    if (backgroundReference) query.set("reference", backgroundReference);
    const reply = await fetch(`/api/capture/${run.source}?${query}`, request);
    if (reply.status === 409 && liveRun === run) {
      backgroundReference = null;
      stopLive();
      localizeText(status, () => t("Boş kadrajın referansı sona erdi. Yeniden kaydet."));
      return;
    }
    if (reply.status === 410 && liveRun === run) {
      stopLive();
      localizeText(status, () => t("Bant oturumu sona erdi. İncelemeyi yeniden başlat."));
      return;
    }
    const response = await expectOk(reply);
    if (response.status === 204) {
      if (liveRun === run) localizeText(status, () => t("Sensör tetik sinyali bekleniyor…"));
      return;
    }
    const payload = await response.json();
    if (liveRun !== run) return;
    const {preview: jpeg, result, analysis_box: analysisBox, frame_status: frameStatus} = payload;
    const bytes = Uint8Array.from(atob(jpeg), character => character.charCodeAt(0));
    showFrame(URL.createObjectURL(new Blob([bytes], {type: "image/jpeg"})),
      run.source === "video" ? t("İncelenen video karesi")
        : result || payload.products?.length ? t("Canlı karede algılanan ürünler işaretlendi") : t("Canlı kamera karesi"));
    if (run.tracked) {
      run.frame++;
      trackedProducts = payload.products;
      renderTrackedProducts();
      localizeText(status, () => run.source === "video" ? t("Video · {time} / {duration} sn · {count} ürün takip ediliyor.", {
        time: number((run.frame - 1) / 30), duration: number(fileVideo.duration), count: number(trackedProducts.length),
      }) : trackedProducts.length ?
        t("{count} ürün takip ediliyor.", {count: number(trackedProducts.length)}) :
        t(run.category === "bottle" ? "Şişe ağzının tamamını ve çevresindeki zemini kadraja al."
          : run.direction === "stationary" ? "Kadraja birbirinden ayrı ürünler yerleştir." : "Bantta ayrı ürünler bekleniyor."));
      preferNewFrame = run.source === "iphone" && run.policy === "fixed"
        && trackedProducts.some(row => !row.decision);
      if (payload.new_ids.length) run.focusId = payload.new_ids.at(-1);
      if (!preferNewFrame && run.focusId && run.source !== "video") {
        const focusId = run.focusId;
        run.focusId = null;
        await refreshResults(focusId);
      }
      return;
    }
    if (frameStatus !== "blurry") run.present = Boolean(result);
    const framing = analysisBox ? t(" · Otomatik kadraj") : "";
    localizeText(status, () => result ? t("Ürün algılandı{framing} · {decision}", {framing, decision: result.decision})
      : frameStatus === "blurry" ? t("Net kare bekleniyor. Bulanık kare puanlanmadı.")
      : t("Ürün bekleniyor. Ürünü tamamen kadraja al."));
    if (result?.image_path) await refreshResults(result.product_id);
  } catch (error) {
    if (liveRun === run) {
      if (run.source === "video") {
        stopLive();
        localizeText(status, () => t(error.message));
        return;
      }
      clearFrame();
      empty.hidden = Boolean(stream);
      localizeText(status, () => t("Kare alınamadı. {error} Yeniden deneniyor…", {error: t(error.message)}));
      delay = 1000;
    }
  } finally {
    livePending = false;
    updateControls();
    if (liveRun === run) scheduleLivePoll(run, delay, preferNewFrame);
    else if (run.tracked) await finishBelt(run);
  }
}

function renderTrackedProducts() {
  const items = trackedProducts.map(row => {
    const item = document.createElement("li");
    const frameIssue = frameIssues[row.error_detail];
    const detail = frameIssue ? `${row.decision} · ${t(frameIssue)}`
      : row.decision ? t("{decision} · Skor {score}", {decision: row.decision, score: number(row.score)})
      : row.has_candidate ? t("Aday kareler değerlendiriliyor") : t("Net ve tam kadraj bekleniyor");
    item.textContent = `${row.product_id.slice(0, 8)} · ${detail}`;
    return item;
  });
  beltProducts.replaceChildren(...items);
  beltProducts.hidden = !items.length;
}

function toggleInspection() {
  if (liveRun) {
    stopLive();
    return;
  }
  const fromVideo = source.value === "file" && isVideoFile();
  if (source.value === "file" && !fromVideo) {
    saveFrame();
    return;
  }
  if (!hardwareTrigger() && inspectionMode.value === "stationary" && !config?.stationary_tracking) {
    localizeText(status, () => t("Bu terminal eski sunucuyu çalıştırıyor. Sunucuyu durdurup güncel projeden yeniden başlat."));
    return;
  }
  if (fromVideo) clearFrame();
  else if (source.value !== "iphone") {
    const reference = backgroundReference;
    stopPreview();
    backgroundReference = reference;
  }
  liveRun = {source: fromVideo ? "video" : source.value, category: category.value, hardware: hardwareTrigger(), present: false,
    modelProfile: modelProfile()};
  if (fromVideo) liveRun.seekController = new AbortController();
  if (!liveRun.hardware) {
    Object.assign(liveRun, {tracked: true, id: crypto.randomUUID().replaceAll("-", ""),
      direction: inspectionMode.value === "stationary" ? "stationary" : beltDirection.value,
      policy: framePolicy.value, glare: glareSelection.checked,
      foreground: usesOptionalForeground() && foregroundScore.checked, frame: 0});
  }
  const hardware = liveRun.hardware;
  localizeText(status, () => hardware ? t("Sensör tetik sinyali bekleniyor…")
    : t(fromVideo ? "Video incelemesi başlatılıyor…" : "Canlı inceleme başlatılıyor…"));
  inspectLive(liveRun);
  updateControls();
}

function decisionBadge(element, decision) {
  element.textContent = decision;
  element.className = `decision ${decision.toLowerCase()}`;
}

function updateEvidenceModel() {
  const data = evidenceData;
  evidenceCompare.disabled = !data?.model_id || Boolean(data.frame_issue) || data.model_id !== activeModel()?.model_id;
  if (data?.frame_issue) localizeText(evidenceStatus, () => t(frameIssues[data.frame_issue]));
  else if (data?.model_id && evidenceCompare.disabled) {
    localizeText(evidenceStatus, () => t("Karşılaştırmak için kayıtla aynı modeli yükle."));
  } else localizeText(evidenceStatus, () => "");
}

async function loadBeltEvidence(productId) {
  if (productId === evidenceId) return;
  evidenceId = productId;
  evidenceData = null;
  evidenceComparison = null;
  clearTimeout(evidenceTimer);
  evidencePanel.hidden = true;
  evidenceTable.hidden = true;
  localizeText(evidenceStatus, () => "");
  evidenceCompare.disabled = true;
  for (const name of ["first", "selected"]) {
    document.getElementById(`evidence-${name}-panel`).removeAttribute("aria-current");
  }
  try {
    const base = `/api/captures/${productId}/evidence`;
    const reply = await fetch(base);
    if (reply.status === 404) return;
    const data = await (await expectOk(reply)).json();
    if (evidenceId !== productId) return;
    evidenceData = data;
    for (const stage of ["first", "selected"]) {
      document.getElementById(`evidence-${stage}`).src = `${base}/${stage}`;
    }
    renderBeltEvidence();
    updateEvidenceModel();
    evidencePanel.hidden = false;
  } catch (error) {
    if (evidenceId === productId) {
      localizeText(evidenceStatus, () => t("Bant karar kaydı açılamadı. {error}", {error: t(error.message)}));
      evidencePanel.hidden = false;
    }
  }
}

function renderBeltEvidence() {
  const data = evidenceData;
  const firstLabel = data.frame_issue ? t("İlk yakalanan kare") : t("İlk uygun kare");
  for (const [stage, label] of [["first", firstLabel], ["selected", t("Seçilen kare")]]) {
    const frame = data[stage];
    const caption = t("{label} · Çekim +{offset} ms · Kalite {quality}", {
      label, offset: number(frame.offset_ms), quality: number(frame.quality),
    });
    document.getElementById(`evidence-${stage}-caption`).textContent = frame.glare_fraction == null ? caption
      : `${caption} · ${t("Parlak alan {ratio}", {
        ratio: new Intl.NumberFormat(locale(), {style: "percent", maximumFractionDigits: 1}).format(frame.glare_fraction),
      })}`;
  }
  const summary = [
    t("{id} · {reason} · {count} aday", {
      id: evidenceId.slice(0, 10), reason: t(selectionReasons[data.selection_reason]), count: number(data.candidate_count),
    }),
    t(data.foreground_mask_profile === "aligned_bottle" ? "Hizalanmış şişe · {decision} · Skor {score}"
      : "Zemin filtresi {state} · {decision} · Skor {score}", {
      state: data.foreground ? t("açık") : t("kapalı"), decision: data.decision, score: number(data.score),
    }),
    t(data.decision_budget_start === "processing_turn" ? "İşlem sırası geldiğinde ürün bütçesi {time} ms"
      : "Kare seçildiğinde sanal ayırmaya {time} ms", {time: number(data.remaining_at_selection_ms)}),
    t(data.timing_clock === "video" ? "Video zamanında kare seçimi +{time} ms" : "Model işlemine başlama +{time} ms",
      {time: number(data.selection_ms)}),
    t("İşlem ve güvenlik payından sonra {time} ms", {time: number(data.remaining_after_reserve_ms)}),
  ];
  if (data.frame_budget_ms != null) {
    summary.push(t("Kare toplama bütçesi {budget} ms · Ürün başına işlem payı {reserve} ms · Sıradaki ürün {count}", {
      budget: number(data.frame_budget_ms), reserve: number(data.processing_reserve_per_product_ms),
      count: number(data.queued_products),
    }));
  }
  document.getElementById("evidence-summary").textContent = summary.join(" · ");
}

function playBeltEvidence() {
  if (!evidenceData) return;
  clearTimeout(evidenceTimer);
  const first = document.getElementById("evidence-first-panel");
  const selected = document.getElementById("evidence-selected-panel");
  first.setAttribute("aria-current", "step");
  selected.removeAttribute("aria-current");
  const pause = Math.max(180, evidenceData.selected.offset_ms - evidenceData.first.offset_ms);
  evidenceTimer = setTimeout(() => {
    first.removeAttribute("aria-current");
    selected.setAttribute("aria-current", "step");
  }, pause);
}

async function compareBeltEvidence() {
  const productId = evidenceId;
  const profile = modelProfile();
  evidenceCompare.disabled = true;
  localizeText(evidenceStatus, () => t("Kayıtlı kareler tekrar puanlanıyor…"));
  try {
    const reply = await expectOk(await fetch(`/api/captures/${productId}/evidence/compare?model_profile=${profile}`, {method: "POST"}));
    const {comparison} = await reply.json();
    if (productId !== evidenceId || profile !== modelProfile()) return;
    evidenceComparison = comparison;
    renderEvidenceComparison();
    localizeText(evidenceStatus, () => t("Çevrimdışı karşılaştırma. Kalan süre, kayıt sırasında ölçülen aynı model süresiyle hesaplanır."));
  } catch (error) {
    if (productId === evidenceId && profile === modelProfile()) localizeText(evidenceStatus, () => t(error.message));
  } finally {
    if (productId === evidenceId && profile === modelProfile()) evidenceCompare.disabled = false;
  }
}

function renderEvidenceComparison() {
  document.getElementById("evidence-rows").replaceChildren(...evidenceComparison.map(item => {
    const row = document.createElement("tr");
    for (const value of [item.frame === "first" ? t("İlk uygun") : t("Seçilen"),
      t(item.aligned_bottle ? "Hizalanmış şişe" : item.foreground ? "Azaltıldı" : "Kırpımın tamamı"),
      number(item.score), item.decision, number(item.remaining_ms)]) {
      row.insertCell().textContent = value;
    }
    return row;
  }));
  evidenceTable.hidden = false;
}

function showResult(row) {
  selectedInspection = row;
  renderInspection(row);
  loadBeltEvidence(row.product_id);
}

function renderInspection(row) {
  document.getElementById("result").hidden = false;
  decisionBadge(document.getElementById("result-decision"), row.decision);
  document.getElementById("product").textContent = `${t(labels[row.category])} · ${row.product_id.slice(0, 10)}`;
  const metrics = [
    [t("Anomali skoru"), number(row.score)],
    ["Model", row.model_id || "—"],
    [t("Eşik"), thresholdNumber(row.tau)],
    [t("REVIEW payı"), thresholdNumber(row.delta)],
    [t("Sabit eşik kararı"), row.baseline_decision],
    [t("Karar nedeni"), t(labels[row.reason] || row.reason || "")],
    [t("Kare alımı"), `${number(row.acquisition_ms)} ms`],
    [t("Model süresi"), row.inference_ms === null ? "—" : `${number(row.inference_ms)} ms`],
    [t(row.source === "video" ? "Ölçülen karar süresi" : "Görüntüden karara"), `${number(row.decision_ms)} ms`],
    [t("Simüle süre bütçesi"), `${number(row.required_ms)} / ${number(row.remaining_ms)} ms`],
  ];
  document.getElementById("result-metrics").replaceChildren(...metrics.map(([label, value]) => {
    const pair = document.createElement("div");
    const term = document.createElement("dt");
    const text = document.createElement("dd");
    term.textContent = label;
    text.textContent = value;
    pair.append(term, text);
    return pair;
  }));
  const error = document.getElementById("result-error");
  error.textContent = row.error_detail === "model_unavailable" ? t("Analiz modeli yüklenmedi.")
    : t(frameIssues[row.error_detail] || row.error_detail || "");
  error.hidden = !error.textContent;
  const image = document.getElementById("result-image");
  const analyzed = document.getElementById("result-analysis");
  image.hidden = !row.image_path;
  analyzed.hidden = !row.image_path;
  if (row.image_path) {
    const imagePath = `/api/captures/${row.product_id}?marked=1`;
    if (image.getAttribute("src") !== imagePath) image.src = imagePath;
    analyzed.href = `/api/captures/${row.product_id}?analysis=1`;
  } else {
    image.removeAttribute("src");
    analyzed.removeAttribute("href");
  }
}

async function refreshResults(focusId) {
  try {
    const reply = await expectOk(await fetch("/api/results"));
    inspectionHistory = await reply.json();
    renderHistory();
    const {records} = inspectionHistory;
    const selected = records.find(row => row.product_id === focusId) || records[0];
    if (selected) showResult(selected);
  } catch (error) {
    localizeText(historyStatus, () => t("Geçmiş yüklenemedi. {error}", {error: t(error.message)}));
  }
}

function renderHistory() {
  const {counts, records} = inspectionHistory;
  for (const name of ["PASS", "REJECT", "REVIEW"]) {
    document.getElementById(`count-${name.toLowerCase()}`).textContent = number(counts[name]);
  }
  localizeText(historyStatus, () => records.length ? t("Son {count} kayıt", {count: number(records.length)})
    : t("Henüz inceleme kaydı yok."));
  document.getElementById("history-table").hidden = !records.length;
  document.getElementById("history-rows").replaceChildren(...records.map(row => {
    const tr = document.createElement("tr");
    const values = [
      row.product_id.slice(0, 10), new Date(row.inspected_at).toLocaleString(locale()),
      t(labels[row.category]), t(labels[row.source]), number(row.score), row.decision,
      `${number(row.decision_ms)} ms`,
    ];
    for (const [index, value] of values.entries()) {
      const cell = tr.insertCell();
      if (index === 5) {
        const badge = document.createElement("span");
        decisionBadge(badge, value);
        cell.append(badge);
      } else {
        cell.textContent = value;
      }
    }
    const detail = document.createElement("button");
    detail.textContent = t("Aç");
    detail.setAttribute("aria-label", t("{id} incelemesini aç", {id: row.product_id.slice(0, 10)}));
    detail.addEventListener("click", () => {
      showResult(row);
      document.getElementById("result").scrollIntoView({block: "nearest"});
    });
    tr.insertCell().append(detail);
    return tr;
  }));
}

source.addEventListener("change", changeSource);
device.addEventListener("change", openPreview);
imageFile.addEventListener("change", () => {
  if (isVideoFile()) inspectionMode.value = "belt";
  showFile();
});
fileVideo.addEventListener("loadeddata", updateControls);
fileVideo.addEventListener("error", () => {
  if (fileVideoUrl && !liveRun) localizeText(status, () => t("Video okunamadı. Tarayıcının desteklediği bir video seç."));
  updateControls();
});
start.addEventListener("click", openPreview);
background.addEventListener("click", learnBackground);
inspectionMode.addEventListener("change", updateControls);
framePolicy.addEventListener("change", updateControls);
document.getElementById("play-evidence").addEventListener("click", playBeltEvidence);
evidenceCompare.addEventListener("click", compareBeltEvidence);
capture.addEventListener("click", toggleInspection);
video.addEventListener("loadeddata", updateControls);
window.addEventListener("pagehide", () => {
  stopLive();
  stopPreview();
});
document.getElementById("refresh").addEventListener("click", () => refreshResults());
category.addEventListener("change", () => {
  updateControls();
  localizeText(thresholdStatus, () => "");
  if (thresholdSettings?.model_id !== activeModel()?.model_id) refreshProfile();
  else showThresholds();
});
function refreshProfile() {
  renderModelStatus();
  evidenceComparison = null;
  evidenceTable.hidden = true;
  updateEvidenceModel();
  localizeText(thresholdStatus, () => "");
  loadThresholds();
}
originalMvtec.addEventListener("change", refreshProfile);
bottleAlignment.addEventListener("change", refreshProfile);
thresholdForm.addEventListener("submit", event => {
  event.preventDefault();
  changeThreshold(false);
});
thresholdReset.addEventListener("click", () => changeThreshold(true));
stationOptions.forEach(control => control.addEventListener("change", saveStationOptions));
document.addEventListener("stationlanguagechange", () => {
  numbers = new Intl.NumberFormat(locale(), {maximumFractionDigits: 3});
  thresholdNumbers = new Intl.NumberFormat(locale(), {maximumSignificantDigits: 7});
  if (selectedInspection) renderInspection(selectedInspection);
  if (liveRun?.tracked) renderTrackedProducts();
  updateControls();
  showThresholds({updateValues: false});
  if (inspectionHistory) renderHistory();
  if (evidenceData) renderBeltEvidence();
  if (evidenceComparison) renderEvidenceComparison();
  saveStationOptions();
});

updateControls();
refreshResults();

function renderModelStatus() {
  const modelStatus = document.getElementById("model-status");
  const modelNames = {
    "camera-bottle-rim-": "Kamera kalibrasyonu · PatchCore",
    "camera-bottle-palette-v1-": "Kamera kalibrasyonu · PatchCore",
    "camera-nut-reference-v1-": "Kamera somun referansları · PatchCore",
    "camera-lighting-v1-": "Renk ve ışık toleransı · PatchCore",
    "camera-metal-nut-palette-v1-": "Metal somun kamera renk profili · PatchCore",
    "camera-scene-v1-": "Arka plan ve gölge toleransı · PatchCore",
    "camera-hazelnut-palette-v1-": "Fındık kabuk paleti · PatchCore",
    "camera-hazelnut-v1-": "Fındık kamera kalibrasyonu · PatchCore",
    "camera-color-v2-": "Yüksek renk toleranslı PatchCore",
    "camera-color-v1-": "Renk toleranslı PatchCore",
    "cad_assembly-": "CAD-SD montaj modeli",
    "m14_side_preview-": "M14 yan görünüm · ön deneme",
  };
  const modelId = activeModel()?.model_id;
  const modelName = originalMvtec.checked ? "Orijinal MVTec · PatchCore"
    : Object.entries(modelNames).find(([prefix]) => modelId?.startsWith(prefix))?.[1];
  localizeText(modelStatus, () => t(modelName || (modelId ? "Yerel model hazır" : "Model yüklenmedi")));
  modelStatus.classList.toggle("ready", Boolean(modelId));
}

fetch("/api/config").then(expectOk).then(response => response.json()).then(settings => {
  config = settings;
  for (const name of ["android", "industrial"]) {
    source.querySelector(`option[value="${name}"]`).disabled = !config[name];
  }
  if (config.android !== config.industrial) source.value = config.android ? "android" : "industrial";
  restoreStationOptions();
  if (!config.original_mvtec) originalMvtec.checked = false;
  document.getElementById("original-mvtec-unavailable").hidden = Boolean(config.original_mvtec);
  renderModelStatus();
  updateEvidenceModel();
  changeSource();
  loadThresholds();
}).catch(error => {
  localizeText(status, () => t("Ayarlar yüklenemedi. {error}", {error: t(error.message)}));
});
