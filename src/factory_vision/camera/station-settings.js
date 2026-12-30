"use strict";

function modelProfile() {
  if (originalMvtec.checked && config?.original_mvtec) return "original_mvtec";
  if (fvFusion.checked && config?.fusion) return "fusion";
  if (hybridFracture.checked && config?.hybrid) return "configured";
  if (fvCamera.checked && config?.unaligned_camera) return "configured_unaligned";
  if (fvCamera.checked && config && !config.hybrid) return "configured";
  return null;
}

function selectedProfile() {
  switch (modelProfile()) {
    case "original_mvtec": return config.original_mvtec;
    case "fusion": return config.fusion;
    case "configured_unaligned": return config.unaligned_camera;
    case "configured": return config;
    default: return null;
  }
}

function usesOptionalForeground() {
  return Boolean(selectedProfile()?.foreground_scoring);
}

function filterEnabled() {
  return usesOptionalForeground() && !hardwareTrigger() && foregroundScore.checked;
}

function activeModel() {
  const profile = selectedProfile();
  return filterEnabled() && profile.filtered_model_id
    ? {...profile, model_id: profile.filtered_model_id} : profile;
}

function profileQuery() {
  return new URLSearchParams({model_profile: modelProfile(), foreground: filterEnabled() ? "1" : "0"}).toString();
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
      if (control === framePolicy) updateFramePolicies();
      const value = values[control.id];
      if (control.type === "checkbox") {
        if (typeof value === "boolean") control.checked = value;
      }
      else if (Array.from(control.options).some(option => !option.disabled && option.value === value)) control.value = value;
    }
  } catch { /* Ignore invalid or unavailable storage. */ }
}

function showThresholds({updateValues = true} = {}) {
  const setting = thresholdSettings?.categories[category.value];
  byId("active-threshold").textContent = setting ? thresholdNumber(setting.tau) : "";
  byId("threshold-context").textContent = setting
    ? `${t(labels[category.value])} · ${setting.custom ? t("Özel ayar") : t("Model kalibrasyonu")}`
    : t("Eşik ayarı için kategoriye ait bir model yüklenmeli.");
  thresholdFields.disabled = !setting || updatingThreshold;
  thresholdReset.disabled = !setting?.custom;
  if (updateValues) {
    thresholdTau.value = setting ? decimal(setting.tau) : "";
    thresholdDelta.value = setting ? decimal(setting.delta) : "";
  }
  byId("threshold-range").textContent = setting
    ? t("Etkin REVIEW aralığı {min} – {max}", {
      min: thresholdNumber(setting.review_min), max: thresholdNumber(setting.review_max),
    })
    : "";
}

async function loadThresholds() {
  thresholdSettings = null;
  updatingThreshold = Boolean(activeModel()?.model_id);
  showThresholds();
  updateControls();
  if (!updatingThreshold) return;
  try {
    thresholdSettings = await requestJSON(`/api/thresholds?${profileQuery()}`);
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
    thresholdSettings = await requestJSON(`/api/thresholds?${profileQuery()}`, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    });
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

function renderModelStatus() {
  const modelStatus = byId("model-status");
  const modelNames = {
    "fv-fusion-v2-": "FV Fusion · Kırık, çatlak ve yüzey analizi (PatchCore)",
    "hybrid-fracture-v1-": "Hibrit kırık ve çatlak analizi (PatchCore)",
    "camera-bottle-palette-v1-": "Kamera kalibrasyonu · PatchCore",
    "camera-nut-reference-v1-": "Kamera somun referansları · PatchCore",
    "camera-lighting-v1-": "Renk ve ışık toleransı · PatchCore",
    "camera-metal-nut-palette-v1-": "Metal somun kamera renk profili · PatchCore",
    "camera-scene-v1-": "Arka plan ve gölge toleransı · PatchCore",
    "camera-hazelnut-palette-v1-": "Fındık kabuk paleti · PatchCore",
    "camera-hazelnut-v1-": "Fındık kamera kalibrasyonu · PatchCore",
    "camera-color-v2-": "Yüksek renk toleranslı PatchCore",
    "camera-color-v1-": "Renk toleranslı PatchCore",
  };
  const modelId = activeModel()?.model_id;
  const modelName = !modelProfile() ? "Model seçin"
    : fvCamera.checked && config.unaligned_camera ? "FV Kamera · Genel kusur analizi (PatchCore)"
    : originalMvtec.checked ? "Orijinal MVTec · PatchCore"
    : Object.entries(modelNames).find(([prefix]) => modelId?.startsWith(prefix))?.[1];
  localizeText(modelStatus, () => t(modelName || (modelId ? "Yerel model hazır" : "Model yüklenmedi")));
  modelStatus.classList.toggle("ready", Boolean(modelId));
}
