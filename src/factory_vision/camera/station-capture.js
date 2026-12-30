"use strict";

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
  byId("device-row").hidden = !device.options.length;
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
    const {reference} = await requestJSON(`/api/capture/${source.value}?${query}`, request);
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
    const query = new URLSearchParams(profileQuery());
    query.set("category", category.value);
    const frame = await requestJSON(
      `/api/capture/file?${query}`,
      {method: "POST", body: imageFile.files[0]},
    );
    trackedProducts = frame.products || [];
    renderTrackedProducts();
    localizeText(status, () => frame.products
      ? t("{count} ürün ayrı ayrı incelendi. Ayrıntılar için bir ürün seç.", {count: frame.products.length})
      : t("İnceleme kaydı tamamlandı."));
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
    const {new_ids: ids} = await requestJSON(`/api/belt/${run.id}/finish`, {method: "POST"});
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
      if (run.direction !== "stationary") {
        query.set("strategy", run.strategy);
        query.set("quota", run.quota);
      }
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
  const items = trackedProducts.map((row, index) => {
    const item = document.createElement("li");
    const frameIssue = frameIssues[row.error_detail];
    const detail = frameIssue ? `${row.decision} · ${t(frameIssue)}`
      : row.decision ? t("{decision} · Skor {score}", {decision: row.decision, score: number(row.score)})
      : row.has_candidate ? t("Aday kareler değerlendiriliyor") : t("Net ve tam kadraj bekleniyor");
    if (row.source === "file") {
      const button = create("button", `${index + 1} · ${detail}`);
      button.type = "button";
      button.dataset.productId = row.product_id;
      button.setAttribute("aria-pressed", String(selectedInspection?.product_id === row.product_id));
      button.addEventListener("click", () => showResult(row));
      item.append(button);
    } else {
      item.textContent = [row.product_id.slice(0, 8), row.strategy, detail].filter(Boolean).join(" · ");
    }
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
  if (capture.disabled || !activeModel()?.model_id) return;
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
      strategy: beltStrategy.value, quota: beltQuota.value, policy: framePolicy.value, glare: glareSelection.checked,
      foreground: filterEnabled(), frame: 0});
  }
  const hardware = liveRun.hardware;
  localizeText(status, () => hardware ? t("Sensör tetik sinyali bekleniyor…")
    : t(fromVideo ? "Video incelemesi başlatılıyor…" : "Canlı inceleme başlatılıyor…"));
  inspectLive(liveRun);
  updateControls();
}
