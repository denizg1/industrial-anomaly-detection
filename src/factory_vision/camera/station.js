"use strict";

const {t, locale, message: localizeText, decimal} = stationLanguage;

const source = byId("source");
const device = byId("device");
const video = byId("video");
const fileVideo = byId("file-video");
const preview = byId("preview");
const empty = byId("empty");
const start = byId("start");
const background = byId("background");
const capture = byId("capture");
const status = byId("status");
const category = byId("category");
const originalMvtec = byId("original-mvtec");
const fvCamera = byId("fv-camera");
const fvFusion = byId("fv-fusion");
const hybridFracture = byId("hybrid-fracture");
const inspectionMode = byId("inspection-mode");
const beltDirection = byId("belt-direction");
const beltStrategy = byId("belt-strategy");
const beltQuota = byId("belt-quota");
const beltProducts = byId("belt-products");
const framePolicy = byId("frame-policy");
const glareSelection = byId("glare-selection");
const foregroundScore = byId("foreground-score");
const stationOptions = [source, category, inspectionMode, beltDirection, beltStrategy, beltQuota, framePolicy, foregroundScore, glareSelection];
const stationOptionsKey = "factory-vision-camera-options";
const evidencePanel = byId("belt-evidence");
const evidenceStatus = byId("evidence-status");
const evidenceTable = byId("evidence-table");
const evidenceCompare = byId("compare-evidence");
const selectionReasons = {
  stable_rim: "İki karede tutarlı şişe çapı",
  first: "İlk uygun kare", candidate_limit: "Aday kare sınırı", wait_limit: "Bekleme sınırı",
  deadline: "Ayırma süresi daraldı", left_view: "Ürün görünümü kayboldu", stopped: "İnceleme durduruldu",
};
const frameIssues = {
  category_mismatch: "Görüntü seçilen ürünle eşleşmedi. Kategoriyi kontrol edin. Puan verilmedi.",
  category_uncertain: "Ürün kategorisi doğrulanamadı. Ürünü tek başına ve net gösterin. Puan verilmedi.",
  frame_quality_insufficient: "Kare yeterince net olmadığı için puanlanmadı.",
  frame_glare_excessive: "Metal yüzeyde yoğun parlama olduğu için kare puanlanmadı.",
  frame_not_isolated: "Ürün tam ve ayrı görünmediği için puanlanmadı.",
  frame_no_product: "Fotoğrafta maske oluşturulabilecek bir ürün bulunamadı.",
  ambiguous_shell_opening: "Kabuktaki açıklık delik veya ince çatlak olabilir. Ürünü kontrol edin.",
  ambiguous_metal_edge: "Somun kenarındaki açıklık çatlak veya şekil farkı olabilir. Ürünü kontrol edin.",
  metal_bore_not_visible: "Somunun merkez deliği net görünmüyor. Ürünü ortalayıp yeniden çekin.",
  surface_not_visible: "Analiz için yeterli ürün yüzeyi görünmüyor.",
  bottle_rim_obscured: "Şişe ağzını örten bir nesne veya yoğun parlama olabilir. Yeniden çekin.",
  bottle_rim_low_contrast: "Şişe ağzındaki ayrıntılar yetersiz. Ağzın tamamını netleştirin.",
  bottle_rim_not_visible: "Şişe ağzı bütünüyle ve yeterince net görünmediği için kare puanlanmadı.",
};
const imageFile = byId("image-file");
const historyStatus = byId("history-status");
const thresholdForm = byId("threshold-form");
const thresholdFields = byId("threshold-fields");
const thresholdTau = byId("threshold-tau");
const thresholdDelta = byId("threshold-delta");
const thresholdReset = byId("threshold-reset");
const thresholdStatus = byId("threshold-status");
const labels = {
  bottle: "Bottle", metal_nut: "Metal Nut", hazelnut: "Hazelnut",
  mac_camera: "iPhone / Mac", android: "Android", industrial: "Area-scan", file: "Dosya", video: "Video dosyası",
  below_threshold: "Eşiğin altında", at_or_above_threshold: "Eşikte veya üzerinde",
  risk_pass: "Risk sınırının altında", risk_reject: "Risk sınırında veya üzerinde",
  review_capacity_exceeded: "REVIEW kotası doldu", review_deadline_missed: "REVIEW süresi aşıldı",
  fallback_deadline_missed: "Son ret süresi aşıldı", rejector_busy: "Ayırıcı meşgul",
  primary_reject: "İlk ret", review: "REVIEW", fallback_reject: "Yedek ret",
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
  trackedProducts = [];
  renderTrackedProducts();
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

function updateFramePolicies() {
  const adaptive = framePolicy.querySelector('option[value="adaptive"]');
  if (inspectionMode.value === "belt") {
    const label = t("Uyarlamalı seçim · kalan süreye göre");
    if (!adaptive) framePolicy.add(new Option(label, "adaptive"));
    else if (adaptive.text !== label) adaptive.text = label;
  } else if (adaptive) {
    if (adaptive.selected) framePolicy.value = "first";
    adaptive.remove();
  }
}

function updateControls() {
  updateFramePolicies();
  const hardware = hardwareTrigger();
  const fromFile = source.value === "file";
  const fromVideo = fromFile && isVideoFile();
  const canTrack = !hardware && (!fromFile || fromVideo);
  const busy = saving || livePending || Boolean(liveRun) || learningBackground;
  byId("inspection-mode-row").hidden = !canTrack;
  byId("belt-direction-row").hidden = !canTrack || inspectionMode.value !== "belt";
  byId("belt-strategy-row").hidden = byId("belt-direction-row").hidden;
  const batch = fromVideo ? 12 : 100;
  byId("belt-budget").textContent = t("Her {batch} ürünlük partide en fazla {slots} REVIEW. Çıkışlar sanaldır.", {
    batch, slots: Math.floor(batch * Number(beltQuota.value) / 100),
  });
  byId("capture-settings-row").hidden = !canTrack;
  for (const control of [inspectionMode, beltDirection, beltStrategy, beltQuota, framePolicy, glareSelection, device, imageFile]) {
    control.disabled = busy;
  }
  byId("glare-row").hidden = !canTrack || category.value !== "metal_nut" || framePolicy.value === "first";
  originalMvtec.disabled = busy || updatingThreshold || !config?.original_mvtec;
  const cameraAvailable = Boolean(config?.unaligned_camera?.model_id || (!config?.hybrid && config?.model_id));
  for (const [control, available] of [[fvCamera, cameraAvailable], [hybridFracture, config?.hybrid && config.model_id], [fvFusion, config?.fusion?.model_id]]) {
    control.parentElement.hidden = !available;
    control.disabled = busy || updatingThreshold || !available;
  }
  foregroundScore.disabled = busy || updatingThreshold || !usesOptionalForeground();
  const filterHidden = hardware || !usesOptionalForeground();
  byId("foreground-row").hidden = filterHidden;
  const filterContext = byId("filter-context");
  filterContext.hidden = filterHidden;
  filterContext.textContent = t("Zemin filtresi {state}. Eşik ve REVIEW payı seçili analiz ayarlarına aittir.", {
    state: foregroundScore.checked ? t("açık") : t("kapalı"),
  });
  start.hidden = background.hidden = fromFile || hardware;
  start.disabled = !config || busy;
  background.disabled = !config || busy || (source.value === "iphone" && !video.videoWidth);
  background.textContent = backgroundReference ? t("Boş kadrajı yeniden kaydet") : t("Boş kadrajı kaydet");
  const videoUnavailable = fromVideo && (!config?.video_upload || fileVideo.readyState < 2
    || !Number.isFinite(fileVideo.duration) || Boolean(fileVideo.error));
  const needsModel = !liveRun && !activeModel()?.model_id;
  const wrapper = byId("capture-control");
  wrapper.classList.toggle("needs-model", needsModel);
  wrapper.tabIndex = needsModel ? 0 : -1;
  byId("model-hint").hidden = !needsModel;
  capture.disabled = !liveRun && (needsModel || !config || busy || updatingThreshold || videoUnavailable
    || (fromFile && !imageFile.files.length));
  source.disabled = category.disabled = busy || updatingThreshold;
  capture.classList.toggle("stop", Boolean(liveRun));
  capture.textContent = liveRun ? t("Durdur") : fromVideo ? t("Videoyu incele")
    : fromFile ? t("Ürünü incele") : t("İncelemeye başla");
}

function changeSource() {
  stopPreview();
  byId("device-row").hidden = source.value !== "iphone" || !device.options.length;
  byId("file-row").hidden = source.value !== "file";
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

source.addEventListener("change", () => {
  changeSource();
  if (thresholdSettings?.model_id !== activeModel()?.model_id) refreshProfile();
});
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
beltQuota.addEventListener("change", updateControls);
byId("play-evidence").addEventListener("click", playBeltEvidence);
evidenceCompare.addEventListener("click", compareBeltEvidence);
capture.addEventListener("click", toggleInspection);
video.addEventListener("loadeddata", updateControls);
window.addEventListener("pagehide", () => {
  stopLive();
  stopPreview();
});
byId("refresh").addEventListener("click", () => refreshResults());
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
for (const control of [originalMvtec, fvCamera, hybridFracture, fvFusion, foregroundScore]) {
  control.addEventListener("change", refreshProfile);
}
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
  if (trackedProducts.length) renderTrackedProducts();
  updateControls();
  showThresholds({updateValues: false});
  if (inspectionHistory) renderHistory();
  if (evidenceData) renderBeltEvidence();
  if (evidenceComparison) renderEvidenceComparison();
  saveStationOptions();
});

updateControls();
refreshResults();

requestJSON("/api/config").then(settings => {
  config = settings;
  for (const name of ["android", "industrial"]) {
    source.querySelector(`option[value="${name}"]`).disabled = !config[name];
  }
  if (config.android !== config.industrial) source.value = config.android ? "android" : "industrial";
  restoreStationOptions();
  document.querySelectorAll('input[name="model"]').forEach(input => { input.checked = false; });
  byId("original-mvtec-unavailable").hidden = Boolean(config.original_mvtec);
  renderModelStatus();
  updateEvidenceModel();
  changeSource();
  loadThresholds();
}).catch(error => {
  localizeText(status, () => t("Ayarlar yüklenemedi. {error}", {error: t(error.message)}));
});
