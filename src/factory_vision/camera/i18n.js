"use strict";

const stationLanguage = (() => {
  const english = {
    "Kamera istasyonu · Factory Vision": "Camera Station · Factory Vision",
    "Deney karşılaştırması · Factory Vision": "Experiment Comparison · Factory Vision",
    "Görsel denetim": "Visual Inspection",
    "Deney karşılaştırması": "Experiment Comparison",
    "Model yükleniyor": "Loading model",
    "Kamera görüntüsü": "Camera feed",
    "Önizlemeyi açarak görüntüyü kontrol et.": "Start the preview to check the camera view.",
    "Kamera önizlemesi": "Camera preview",
    "Kamera seçenekleri yükleniyor.": "Loading camera options…",
    "Takip edilen ürünler": "Tracked products",
    "Yakalama ayarları": "Capture settings",
    "Kamera kaynağı": "Camera source",
    "iPhone / Mac kamerası": "Device camera (webcam or linked phone)",
    "Android · yerel Wi-Fi": "Android · Local Wi-Fi (IP Webcam)",
    "2D area-scan · endüstriyel PC": "2D area-scan camera · Industrial PC",
    "Görüntü dosyası": "Image file",
    "Mac’te görünen kamera": "Available camera",
    "JPEG veya PNG görüntüsü": "JPEG or PNG image",
    "Ürün kategorisi": "Product category",
    "Orijinal MVTec veri setini kullan": "Use the original MVTec dataset",
    "Orijinal MVTec modeli bulunamadı.": "The original MVTec model was not found.",
    "Orijinal MVTec modeli kullanılamıyor.": "The original MVTec model is unavailable.",
    "Geçersiz inceleme modeli profili.": "Invalid inspection model profile.",
    "Orijinal MVTec · PatchCore": "Original MVTec · PatchCore",
    "Bottle": "Bottle",
    "Metal Nut": "Metal Nut",
    "Hazelnut": "Hazelnut",
    "İnceleme modu": "Inspection mode",
    "Hareketsiz ürünler": "Stationary products",
    "Hareketli bant": "Moving conveyor",
    "Ürünlerin ekrandaki hareket yönü": "Direction of travel in the camera view",
    "Soldan sağa": "Left to right",
    "Sağdan sola": "Right to left",
    "Yukarıdan aşağı": "Top to bottom",
    "Aşağıdan yukarı": "Bottom to top",
    "Kare seçimi": "Frame selection",
    "İlk uygun kare": "First usable frame",
    "İlk yakalanan kare": "First captured frame",
    "Kare yeterince net olmadığı için puanlanmadı.": "The frame was too blurry to score.",
    "Ürün tam ve ayrı görünmediği için puanlanmadı.": "The product was not fully or separately visible, so it was not scored.",
    "Bu kayıtta puanlanabilir bir kare bulunamadı.": "This inspection has no frame suitable for scoring.",
    "Bu terminal eski sunucuyu çalıştırıyor. Sunucuyu durdurup güncel projeden yeniden başlat.": "This terminal is running an older server. Stop it and restart it from the updated project.",
    "Sabit bekleme": "Fixed wait",
    "Ayırma süresine göre": "Deadline-aware selection",
    "Zemin etkisini azalt (PatchCore)": "Reduce background influence (PatchCore)",
    "Önizlemeyi aç": "Start preview",
    "Boş kadrajı kaydet": "Save empty scene as reference",
    "İncelemeye başla": "Start inspection",
    "Eşik ayarları": "Threshold settings",
    "Karar eşiği (τ)": "Decision threshold (τ)",
    "REVIEW payı (δ)": "Review margin (δ)",
    "Kaydet": "Save",
    "Kalibrasyona dön": "Restore calibrated values",
    "Son inceleme": "Latest inspection",
    "İncelenen ürünün kaydedilmiş karesi": "Saved frame of the inspected product",
    "Modelin incelediği görüntüyü aç": "Open the crop scored by the model",
    "İnceleme karar kaydı": "Inspection decision record",
    "İlk uygun ürün karesi": "First usable product frame",
    "Modelin incelemesi için seçilen ürün karesi": "Product frame selected for scoring",
    "Kareleri oynat": "Play back the frames",
    "Aynı kaydı karşılaştır": "Compare scoring on this record",
    "Kare": "Frame",
    "Zemin etkisi": "Background handling",
    "Skor": "Score",
    "Karar": "Decision",
    "Kalan süre (ms)": "Time remaining (ms)",
    "İnceleme geçmişi": "Inspection History",
    "CSV indir": "Download CSV",
    "JSON indir": "Download JSON",
    "Yenile": "Refresh",
    "Toplam karar sayıları": "Decision totals",
    "Kayıtlar yükleniyor.": "Loading inspection records…",
    "Ürün": "Product",
    "Zaman": "Time",
    "Kategori": "Category",
    "Kaynak": "Source",
    "Karar süresi": "Decision latency",
    "Ayrıntı": "Details",
    "Kamera istasyonu": "Camera Station",
    "Deney ayarları": "Experiment settings",
    "Veri kaynağı": "Data source",
    "MVTec AD · nihai test": "MVTec AD · Final test",
    "Sentetik demo": "Synthetic demo",
    "Zamanlama ve REVIEW kapasitesi": "Timing scenario and review capacity",
    "Karşılaştırmayı çalıştır": "Run comparison",
    "Yerel deneyler yükleniyor…": "Loading local experiments…",
    "Sanal konveyör": "Virtual conveyor",
    "Rota stratejisi": "Routing strategy",
    "M1 · Skor": "M1 · Score only",
    "M2 · Belirsizlik": "M2 · Uncertainty-aware",
    "M3 · Zaman": "M3 · Deadline-aware",
    "M4 · Belirsizlik ve zaman": "M4 · Uncertainty and deadlines",
    "Önceki": "Previous",
    "Sonraki": "Next",
    "Seçilen ürünün konveyör rotası": "Conveyor route for the selected product",
    "Görüntü girişi": "Image acquisition",
    "Birincil REJECT": "Primary REJECT",
    "↓ REJECT çıkışı": "↓ REJECT outlet",
    "↓ REVIEW çıkışı": "↓ REVIEW lane",
    "PASS çıkışı": "PASS outlet",
    "Normal hat": "Main conveyor",
    "REVIEW kapasitesi": "Review capacity",
    "Dört stratejinin sonuçları": "Results Across the Four Strategies",
    "Özet CSV": "Summary CSV",
    "Tam deney JSON": "Full experiment JSON",
    "Strateji": "Strategy",
    "Kaçan kusur": "Missed defects",
    "Yanlış ret": "False rejects",
    "Geç komut": "Late command",
    "Başarılı REVIEW": "Routed to REVIEW",
    "Fallback REJECT": "Fallback REJECT",
    "Karşılaştırmalı metrik grafikleri": "Strategy comparison charts",
    "Dil": "Language",
    "Aday kare sınırı": "Frame candidate limit reached",
    "Bekleme sınırı": "Maximum wait reached",
    "Ayırma süresi daraldı": "Sorting deadline approaching",
    "Ürün görünümü kayboldu": "Product left the camera view",
    "İnceleme durduruldu": "Inspection stopped",
    "iPhone / Mac": "Device camera",
    "Area-scan": "Area-scan camera",
    "Dosya": "Image file",
    "Eşiğin altında": "Below threshold",
    "Eşikte veya üzerinde": "At or above threshold",
    "Belirsizlik aralığında": "Within the review margin",
    "Süre aşıldı": "Sorting deadline missed",
    "Girdi veya model hatası": "Input or model error",
    "Boş kadrajı yeniden kaydet": "Replace empty-scene reference",
    "Durdur": "Stop",
    "Ürünü incele": "Inspect image",
    "İncelemeye başla, ardından ürünü sensörden geçir.": "Start inspection, then pass the product in front of the sensor.",
    "Kamera tetik girişinden bir kare bekleyecek.": "The camera will capture a frame when it receives a trigger.",
    "Kamera kaynağı seçildi.": "Camera source selected.",
    "İncelemek için bir JPEG veya PNG seç.": "Choose a JPEG or PNG image to inspect.",
    "İncelenecek görüntü dosyası": "Image selected for inspection",
    "Özel ayar": "Custom thresholds",
    "Model kalibrasyonu": "Calibrated values",
    "Eşik ayarı için kategoriye ait bir model yüklenmeli.": "Load a model for this product category to adjust its thresholds.",
    "Eşik ayarı kaydediliyor…": "Saving threshold settings…",
    "Canlı önizleme açık.": "Live preview is on.",
    "Bu tarayıcı yerel kamera erişimini desteklemiyor.": "This browser does not support access to a device camera.",
    "Kamera bağlantısı kesildi.": "Camera disconnected.",
    "Canlı önizleme açık. iPhone kullanıyorsan listeden telefonunu seç.": "Live preview is on. Select your linked phone or webcam from the camera list.",
    "Kamera açılıyor…": "Opening camera…",
    "Kamera karesi alınamadı.": "Could not capture a camera frame.",
    "Boş kadraj kaydediliyor…": "Saving the empty-scene reference…",
    "Boş kadraj kaydedildi. İncelemeyi başlatıp ürünü göster.": "Empty-scene reference saved. Start inspection, then place the product in view.",
    "Ürün inceleniyor…": "Inspecting product…",
    "İnceleme kaydı tamamlandı.": "Inspection saved.",
    "Canlı inceleme durduruldu.": "Live inspection stopped.",
    "Boş kadrajın referansı sona erdi. Yeniden kaydet.": "The empty-scene reference expired. Save a new reference.",
    "Bant oturumu sona erdi. İncelemeyi yeniden başlat.": "The conveyor session ended. Restart inspection.",
    "Sensör tetik sinyali bekleniyor…": "Waiting for the sensor trigger…",
    "Canlı karede algılanan ürünler işaretlendi": "Live frame with detected products outlined",
    "Canlı kamera karesi": "Live camera frame",
    "Aday kareler değerlendiriliyor": "Evaluating candidate frames",
    "Net ve tam kadraj bekleniyor": "Waiting for a sharp, unobstructed frame",
    "Bantta ayrı ürünler bekleniyor.": "Waiting for separated products on the conveyor.",
    "Kadraja birbirinden ayrı ürünler yerleştir.": "Place separated products in the camera view.",
    " · Otomatik kadraj": " · Auto crop",
    "Net kare bekleniyor. Bulanık kare puanlanmadı.": "Waiting for a sharp frame. The blurred frame was skipped.",
    "Ürün bekleniyor. Ürünü tamamen kadraja al.": "Waiting for a product. Place it fully in view.",
    "Canlı inceleme başlatılıyor…": "Starting live inspection…",
    "Seçilen kare": "Selected frame",
    "açık": "on",
    "kapalı": "off",
    "Karşılaştırmak için kayıtla aynı modeli yükle.": "Load the model used for this inspection to compare frames.",
    "Kayıtlı kareler tekrar puanlanıyor…": "Rescoring the recorded frames…",
    "İlk uygun": "First usable",
    "Seçilen": "Selected",
    "Azaltıldı": "Background reduced",
    "Kırpımın tamamı": "Full crop",
    "Çevrimdışı karşılaştırma. Kalan süre, kayıt sırasında ölçülen aynı model süresiyle hesaplanır.": "Offline comparison. Remaining time uses the same recorded inference duration for every run.",
    "Anomali skoru": "Anomaly score",
    "Eşik": "Threshold",
    "REVIEW payı": "Review margin",
    "Sabit eşik kararı": "Score-only decision",
    "Karar nedeni": "Decision reason",
    "Kare alımı": "Frame acquisition",
    "Model süresi": "Inference time",
    "Görüntüden karara": "Frame-to-decision time",
    "Simüle süre bütçesi": "Simulated timing budget",
    "Analiz modeli yüklenmedi.": "No inspection model loaded.",
    "Henüz inceleme kaydı yok.": "No inspection records yet.",
    "Aç": "Open",
    "Yerel model hazır": "Local model ready",
    "Model yüklenmedi": "No model loaded",
    "Arka plan ve gölge toleransı · PatchCore": "PatchCore · Background and shadow tolerance",
    "Fındık kabuk paleti · PatchCore": "PatchCore · Hazelnut shell color profile",
    "Fındık kamera kalibrasyonu · PatchCore": "PatchCore · Hazelnut camera calibration",
    "Yüksek renk toleranslı PatchCore": "PatchCore · Extended color tolerance",
    "Renk toleranslı PatchCore": "PatchCore · Color tolerance",
    "CAD-SD montaj modeli": "CAD-SD assembly model",
    "M14 yan görünüm · ön deneme": "M14 side-view model · Pilot",
    "Normal hız": "Nominal conveyor speed",
    "Yüksek hız · sıkı zaman sınırı": "High speed · Tight sorting deadline",
    "Artırılmış işlem gecikmesi": "Increased processing delay",
    "Örnek sanal konveyör": "Example conveyor simulation",
    "Birincil ayırma süresi yetersiz": "Insufficient time at the primary sorter",
    "Teknik hata": "Technical error",
    "Geçersiz görüntü": "Invalid image",
    "Çıkarım hatası": "Inference failed",
    "REVIEW kapasitesi doldu": "Review capacity reached",
    "REVIEW süresi aşıldı": "Review routing deadline missed",
    "Zamanında komut": "Command issued on time",
    "Aktüatör meşgul": "Actuator busy",
    "Kaçan kusur (MDR)": "Missed defect rate (MDR)",
    "Yanlış ret (FRR)": "False reject rate (FRR)",
    "Geç komut (LSCR)": "Late sorting command rate (LSCR)",
    "Başarılı REVIEW (MRR)": "Manual review rate (MRR)",
    "Deney çalıştırılamadı.": "Could not run the experiment.",
    "İstek tamamlanamadı.": "Could not complete the request.",
    "Sentetik demo, örnek skorlarla üretilir. Bilgisayar performansı ölçülmez.": "The synthetic demo uses sample scores and does not measure computer performance.",
    "MVTec AD nihai test skorları kullanılır. Konveyör gecikmeleri simülasyona aittir.": "This experiment replays MVTec AD final-test scores with simulated conveyor delays.",
    "Komut yok": "No command issued",
    "Ürün kimliği": "Product ID",
    "Anomali eşiği (τ)": "Anomaly threshold (τ)",
    "Belirsizlik payı (δ)": "Uncertainty margin (δ)",
    "Strateji kararı": "Strategy decision",
    "Nihai çıkış": "Final outlet",
    "Yok": "None",
    "Dört strateji aynı girdilerle çalıştırılıyor…": "Running all four strategies with the same inputs…",
    "Sentetik demo · Örnek skorlar": "Synthetic demo · Sample scores",
    "Senaryo seçildi. Karşılaştırmayı çalıştır.": "Scenario selected. Run the comparison to see its results.",
    "Yerel MVTec AD skorları bulunamadı. Sentetik demo kullanılabilir.": "Local MVTec AD scores were not found. You can still run the synthetic demo.",
    "Eşik ve belirsizlik payı sayı olmalı.": "Enter a number for both the threshold and the uncertainty margin.",
    "Eşik ve belirsizlik payı sonlu, sıfır veya pozitif olmalı.": "The threshold and uncertainty margin must be finite numbers greater than or equal to zero.",
    "Yerel deney ayarları okunamadı.": "Could not read the local experiment settings.",
    "Boş kadrajın referansı sona erdi. Lütfen yeniden kaydet.": "The empty-scene reference expired. Save a new reference.",
    "Geçersiz kare seçimi veya zemin ayarı.": "Invalid frame selection or background setting.",
    "Zemin etkisini azaltmak için bir PatchCore modeli yükle.": "Load a PatchCore model to reduce background influence.",
    "Bant oturumunun kamera ayarı veya kare sırası değişti.": "The camera settings or frame order changed during the conveyor session.",
    "Bu kayıt için kare kanıtı bulunamadı.": "No frame evidence was found for this inspection.",
    "Karşılaştırma isteği geçerli bir JSON nesnesi olmalı.": "Send the comparison request as a valid JSON object.",
    "Karşılaştırma isteği eksik.": "The comparison request is incomplete.",
    "Veri kaynağı ve senaryo seçilmeli.": "Select a data source and a scenario.",
    "Yerel deney verileri okunamadı.": "Could not read the local experiment data.",
    "Eşik ayarları okunamadı.": "Could not read the threshold settings.",
    "Eşik ayarlamak için bir model yüklenmeli.": "Load a model before adjusting its thresholds.",
    "Eşik isteği geçerli bir JSON nesnesi olmalı.": "Send the threshold request as a valid JSON object.",
    "Eşik isteği eksik.": "The threshold request is incomplete.",
    "Etkin model değişti. Paneli yenileyip tekrar deneyin.": "The active model changed. Refresh the dashboard and try again.",
    "Seçilen kategori için eşik bulunamadı.": "No threshold was found for the selected category.",
    "Eşik ayarları kaydedilemedi.": "Could not save the threshold settings.",
    "Veri kaynağı veya senaryo geçersiz.": "Invalid data source or scenario.",
    "Yerel MVTec AD skor dosyası, manifest veya deney ayarı bulunamadı.": "The local MVTec AD scores, manifest, or experiment configuration could not be found.",
    "Karşılaştırma için kayıtla aynı PatchCore modelini yükle.": "Load the PatchCore model used for this inspection to compare frames.",
    "Kamera {index}": "Camera {index}",
    "Etkin REVIEW aralığı {min} – {max}": "Active review range: {min}–{max}",
    "Eşikler yüklenemedi. {error}": "Could not load thresholds. {error}",
    "{category} model kalibrasyonuna döndü.": "Restored the calibrated thresholds for {category}.",
    "{category} için eşik ayarı kaydedildi.": "Saved the threshold settings for {category}.",
    "Kamera açılamadı. {error}": "Could not open the camera. {error}",
    "Bant kaydı kapatılamadı. {error}": "Could not finish the conveyor session. {error}",
    "{decision} · Skor {score}": "{decision} · Score {score}",
    "{count} ürün takip ediliyor.": "Products currently tracked: {count}",
    "Ürün algılandı{framing} · {decision}": "Product detected{framing} · {decision}",
    "Kare alınamadı. {error} Yeniden deneniyor…": "Could not capture a frame. {error} Retrying…",
    "{label} · Çekim +{offset} ms · Kalite {quality}": "{label} · Captured at +{offset} ms · Quality {quality}",
    "Model işlemine başlama +{time} ms": "Scoring started at +{time} ms",
    "{id} · {reason} · {count} aday": "{id} · {reason} · Frame candidates: {count}",
    "Zemin filtresi {state} · {decision} · Skor {score}": "Background filter {state} · {decision} · Score {score}",
    "Kare seçildiğinde sanal ayırmaya {time} ms": "Time to virtual sorter at frame selection: {time} ms",
    "İşlem ve güvenlik payından sonra {time} ms": "Time remaining after processing and safety allowance: {time} ms",
    "Kare toplama bütçesi {budget} ms · Ürün başına işlem payı {reserve} ms · Sıradaki ürün {count}": "Frame collection budget: {budget} ms · Processing reserve per product: {reserve} ms · Products queued: {count}",
    "Bant karar kaydı açılamadı. {error}": "Could not open the conveyor decision record. {error}",
    "Son {count} kayıt": "Recent records: {count}",
    "{id} incelemesini aç": "Open inspection {id}",
    "Geçmiş yüklenemedi. {error}": "Could not load inspection history. {error}",
    "Ayarlar yüklenemedi. {error}": "Could not load settings. {error}",
    "{available} mevcut · {required} gerekli": "{available} available · {required} required",
    "{strategy} · {count} / {capacity} ürün": "{strategy} · Products routed: {count} / {capacity}",
    "{count} fallback komutu · {successful} başarılı · {late} geç": "Fallback commands: {count} issued, {successful} successful, {late} late",
    "MVTec AD · Nihai test · {model}": "MVTec AD · Final test · {model}",
    "{products} ürün · {strategies} strateji · {capacity} REVIEW bütçesi": "{products} products · {strategies} strategies · {capacity} review budget"
  };

  const url = new URL(location.href);
  const storageKey = "factory-vision-language";
  let stored;
  try { stored = localStorage.getItem(storageKey); } catch { /* Storage may be blocked. */ }
  let language = (url.searchParams.get("lang") || stored) === "en" ? "en" : "tr";
  function t(message, fields = {}) {
    if (typeof message !== "string") return "";
    const translated = language === "en" && Object.hasOwn(english, message) ? english[message] : message;
    return translated.replace(/\{(\w+)\}/g, (match, name) => Object.hasOwn(fields, name) ? fields[name] : match);
  }

  const title = document.title;
  const staticText = [];
  const attributes = [];
  // Keep the original markup strings so either language can be applied in place.
  const textNodes = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = textNodes.nextNode(); node; node = textNodes.nextNode()) {
    const original = node.nodeValue;
    const text = original.trim();
    if (Object.hasOwn(english, text)) staticText.push({node, original, text});
  }
  for (const element of document.querySelectorAll("[aria-label], [alt]")) {
    for (const attribute of ["aria-label", "alt"]) {
      if (element.hasAttribute(attribute)) attributes.push([element, attribute, element.getAttribute(attribute)]);
    }
  }

  const liveText = new Map();
  function message(element, render) {
    liveText.set(element, render);
    element.textContent = render();
  }
  function translatePage() {
    document.documentElement.lang = language;
    document.title = t(title);
    for (const {node, original, text} of staticText) {
      if (node.isConnected) node.nodeValue = original.replace(text, () => t(text));
    }
    for (const [element, attribute, original] of attributes) {
      element.setAttribute(attribute, t(original));
    }
    for (const link of document.querySelectorAll("[data-language-link]")) {
      const target = new URL(link.href);
      target.searchParams.set("lang", language);
      link.href = target;
    }
  }

  const picker = document.getElementById("ui-language");
  picker.value = language;
  translatePage();
  picker.addEventListener("change", () => {
    const x = window.scrollX;
    const y = window.scrollY;
    language = picker.value;
    try { localStorage.setItem(storageKey, language); } catch { /* Use the URL fallback. */ }
    url.searchParams.set("lang", language);
    translatePage();
    document.dispatchEvent(new Event("stationlanguagechange"));
    for (const [element, render] of liveText) element.textContent = render();
    try { history.replaceState(history.state, "", url); } catch { /* The selected language remains active. */ }
    window.scrollTo(x, y);
  });
  return {t, picker, message, locale: () => language === "en" ? "en-US" : "tr-TR",
    decimal: value => language === "tr" ? String(value).replace(".", ",") : String(value)};
})();
