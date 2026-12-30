"use strict";

const {t, locale, picker: languagePicker, message: localizeText} = stationLanguage;

const form = byId("experiment-form");
const source = byId("experiment-source");
const scenario = byId("experiment-scenario");
const strategy = byId("experiment-strategy");
const product = byId("experiment-product");
const comparisonCategory = byId("comparison-category");
const runButton = byId("run-comparison");
const results = byId("experiment-results");
const status = byId("experiment-status");
const previous = byId("previous-product");
const next = byId("next-product");
const csvLink = byId("experiment-csv");
const jsonLink = byId("experiment-json");

let fmt = new Intl.NumberFormat(locale(), {maximumFractionDigits: 2});
let scoreFormat = new Intl.NumberFormat(locale(), {maximumSignificantDigits: 7});
let percentFormat = new Intl.NumberFormat(locale(), {style: "percent", maximumFractionDigits: 2});
const categoryNames = {bottle: "Bottle", metal_nut: "Metal Nut", hazelnut: "Hazelnut"};
const timingNames = {
  nominal: "Normal hız", tight_deadline: "Yüksek hız · sıkı zaman sınırı",
  increased_processing: "Artırılmış işlem gecikmesi", demo: "Örnek sanal konveyör",
};
const view = byId("experiment-view");
const studyInputs = ["study-clock", "study-mix", "study-order"].map(byId);
for (let i = 42; i <= 51; i++) studyInputs[2].add(new Option(i, i));
const reasons = {
  risk_pass: "Risk sınırının altında", risk_reject: "Risk sınırında veya üzerinde",
  fallback_deadline_missed: "Son ret süresi aşıldı", rejector_busy: "Aktüatör meşgul",
  below_threshold: "Eşiğin altında", at_or_above_threshold: "Eşikte veya üzerinde",
  uncertain: "Belirsizlik aralığında", deadline_missed: "Birincil ayırma süresi yetersiz",
  input_error: "Teknik hata", invalid_image: "Geçersiz görüntü", inference_failure: "Çıkarım hatası",
  review_capacity_exceeded: "REVIEW kapasitesi doldu", review_deadline_missed: "REVIEW süresi aşıldı",
};
const commands = {on_time: "Zamanında komut", late: "Geç komut", rejector_busy: "Aktüatör meşgul"};
const points = [
  ["primary", "primary_reject", "primary_command"],
  ["review", "review", "review_command"],
  ["fallback", "fallback_reject", "fallback_command"],
];
const metrics = [
  ["Kaçan kusur (MDR)", "missed_defects", "missed_defect_rate_pct"],
  ["Yanlış ret (FRR)", "false_rejects", "false_reject_rate_pct"],
  ["Geç komut (LSCR)", "late_commands", "late_sorting_command_rate_pct"],
  ["REVIEW çıkışı (MRR)", "successful_review_count", "manual_review_rate_pct"],
  ["REVIEW talebi", "requested_review_count", "requested_review_rate_pct"],
  ["Fallback REJECT", "fallback_reject_count", "fallback_reject_rate_pct"],
];

let catalog;
let report;
let exportUrls = [];

function value(number, formatter = fmt) {
  return number == null ? "N/A" : formatter.format(Number(number));
}

function percentage(number) {
  return number == null ? "N/A" : percentFormat.format(number / 100);
}

function ms(seconds) {
  return seconds == null ? "N/A" : `${value(Number(seconds) * 1000)} ms`;
}

function requestExperiment(options) {
  return requestJSON("/api/experiments", options, "Deney çalıştırılamadı.");
}

function clearDownloads() {
  exportUrls.forEach(url => URL.revokeObjectURL(url));
  exportUrls = [];
}

function download(link, data, mime, filename) {
  const url = URL.createObjectURL(new Blob([data], {type: mime}));
  exportUrls.push(url);
  link.href = url;
  link.download = filename;
}

function renderScenarios(selected = "nominal") {
  const scenarios = view.value === "m5" && catalog.m5
    ? [...catalog.m5].sort((a, b) => {
        const layouts = Object.keys(timingNames);
        return layouts.indexOf(a.timing) - layouts.indexOf(b.timing) || a.capacity - b.capacity;
      })
    : catalog[source.value];
  scenario.replaceChildren(...scenarios.map(item => new Option(
    `${t(timingNames[item.timing] || item.timing)} · ${percentage(item.capacity * 100)} REVIEW`, item.id,
  )));
  if (scenarios.some(item => item.id === selected)) scenario.value = selected;
}

function updateScenarios() {
  renderScenarios();
  results.hidden = true;
  report = null;
  clearDownloads();
  localizeText(status, () => source.value === "demo"
    ? t("Sentetik demo, örnek skorlarla üretilir. Bilgisayar performansı ölçülmez.")
    : t("MVTec AD nihai test skorları kullanılır. Konveyör gecikmeleri simülasyona aittir."));
}

function showRoute() {
  if (!report) return;
  const index = Number(product.value);
  const item = report.products[index];
  const route = item.policies[strategy.value];
  const terminal = route.actual_output === "PASS" ? 3 : points.findIndex(point => point[1] === route.exit_point);
  byId("route-input").dataset.reached = "true";
  byId("route-input-state").textContent = route.actual_output === "ERROR"
    ? t(reasons[item.error] || "Teknik hata") : item.product_id.slice(0, 12);
  for (const [order, [id, key, command]] of points.entries()) {
    const point = byId(`route-${id}`);
    point.dataset.reached = String(terminal >= order);
    point.dataset.exit = String(route.exit_point === key);
    point.dataset.command = route[command] || "";
    const timing = item.point_timing[key];
    byId(`route-${id}-time`).textContent = t("{available} mevcut · {required} gerekli", {
      available: ms(timing.available_s), required: ms(timing.required_s),
    });
    const state = byId(`route-${id}-state`);
    state.classList.add("command-state");
    state.textContent = t(commands[route[command]] || "Komut yok");
  }
  const pass = byId("route-pass");
  pass.dataset.reached = pass.dataset.exit = String(route.actual_output === "PASS");

  const details = [
    [t("Ürün kimliği"), item.product_id],
    [t("Kategori"), categoryNames[item.category]],
    [t("Anomali skoru"), value(item.score, scoreFormat)],
    [t("Anomali eşiği (τ)"), value(item.tau, scoreFormat)],
    [t("Belirsizlik payı (δ)"), value(item.delta, scoreFormat)],
    [t("Strateji kararı"), route.decision || "ERROR"],
    [t("Karar nedeni"), (route.routing_reasons || route.decision_reasons).map(reason => t(reasons[reason] || reason)).join(" · ")],
    [t("Nihai çıkış"), route.actual_output],
    ["Fallback REJECT", route.fallback_reason && route.fallback_command
      ? `${t(reasons[route.fallback_reason])} · ${t(commands[route.fallback_command])}` : t("Yok")],
  ];
  if (route.routing_reasons) {
    details.push(["Kalan REVIEW hakkı", route.slots_before + " → " + route.slots_after],
      ["Komut", route.commands.join(" → ") || "Komut yok"],
      ["Kuyruk + işlem", ms(item.queue_wait_s) + " + " + ms(item.injected_processing_s)]);
    if (route.risk_limit != null) details.push(["REVIEW yapılamazsa risk sınırı", value(route.risk_limit, scoreFormat)]);
  }
  renderDetails("experiment-product-details", details);

  const totals = report.routing[strategy.value];
  const capacity = totals.review_capacity_limit;
  byId("review-capacity-label").textContent = t("{strategy} · {count} / {capacity} ürün", {
    strategy: strategy.value, count: value(totals.successful_review_count), capacity: value(capacity),
  });
  const indicator = byId("review-capacity-meter");
  indicator.hidden = capacity === 0;
  indicator.max = capacity || 1;
  indicator.value = totals.successful_review_count;
  byId("fallback-indicator").textContent = t("{count} fallback komutu · {successful} başarılı · {late} geç", {
    count: value(totals.fallback_reject_count), successful: value(totals.successful_fallback_reject_count),
    late: value(totals.failed_fallback_reject_count),
  });
  previous.disabled = index === 0;
  next.disabled = index === report.products.length - 1;
  highlightStrategy();
}

function highlightStrategy() {
  for (const row of results.querySelectorAll("[data-policy]")) {
    row.dataset.selected = String(row.dataset.policy === strategy.value);
  }
}

function showComparison() {
  const rows = report.summary.filter(row => row.category === comparisonCategory.value);
  byId("comparison-count").textContent = t("{count} ürün", {count: value(rows[0].products)});
  byId("experiment-summary").replaceChildren(...rows.map(row => {
    const tr = create("tr");
    tr.dataset.policy = row.policy;
    const title = create("th", row.policy);
    title.scope = "row";
    tr.append(title);
    for (const [, count, rate] of metrics) {
      const cell = create("td", value(row[count]));
      cell.append(create("span", percentage(row[rate]), "rate"));
      tr.append(cell);
    }
    return tr;
  }));

  byId("experiment-charts").replaceChildren(...metrics.slice(0, 4).map(([label, , rate]) => {
    const chart = create("section", null, "metric-chart");
    chart.append(create("h3", t(label)));
    for (const row of rows) {
      const entry = create("div", null, "metric-chart-row");
      entry.dataset.policy = row.policy;
      const meter = create("meter");
      meter.max = 100;
      meter.value = row[rate] ?? 0;
      meter.hidden = row[rate] == null;
      meter.setAttribute("aria-label", `${row.policy} · ${t(label)}`);
      entry.append(create("span", row.policy), meter, create("output", percentage(row[rate])));
      chart.append(entry);
    }
    return chart;
  }));
  highlightStrategy();
}

function renderReport() {
  byId("experiment-provenance").textContent = report.source === "demo"
    ? t("Sentetik demo · Örnek skorlar")
    : t("MVTec AD · Nihai test · {model}", {model: report.metadata.model_id});
  byId("study-delta").hidden = !report.differences;
  byId("comparison-title").textContent = Object.keys(report.routing).join(" · ");
  if (report.differences) {
    byId("study-note").textContent = (report.metadata.clock === "measured"
      ? "Kayıtlı M4 işlem süresi üç strateji için ortak kullanıldı. M5 hızı ölçülmedi."
      : "Senaryodaki varsayımsal işlem süreleri kullanıldı.") +
      " Sanal bant. İlk noktaya gecikme tek başına ret nedeni değildir. M5 belirsiz ürünü süre ve kota varsa REVIEW’a yollar, yoksa doğrulama sınırını kullanır.";
    const slots = report.routing.M5.review_capacity_limit;
    byId("study-note").textContent += locale().startsWith("en")
      ? ` REVIEW slots: ${slots} for ${report.products.length} products.`
      : ` ${report.products.length} ürün için REVIEW kontenjanı: ${slots}.`;
    byId("study-rows").replaceChildren(...report.differences.map(d => {
      const tr = create("tr");
      for (const v of [d.base,d.prevented,d.new_false_rejects,d.additional_escapes,d.recovered,
                       d.review_requests_change,d.review_change,d.good_pass_gain]) tr.append(create("td", String(v)));
      return tr;
    }));
  }
  showComparison();
  showRoute();
}

async function compare(event) {
  event.preventDefault();
  const study = view.value === "m5";
  for (const input of [view, ...studyInputs]) input.disabled = true;
  runButton.disabled = source.disabled = scenario.disabled = languagePicker.disabled = true;
  results.hidden = true;
  report = null;
  localizeText(status, () => study ? "M3 · M4 · M5…" : t("Stratejiler aynı girdilerle çalıştırılıyor…"));
  clearDownloads();
  try {
    const reply = await requestExperiment({
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(study
        ? {source: "m5", scenario: [scenario.value,...studyInputs.map(x => x.value)].join("|")}
        : {source: source.value, scenario: scenario.value, include_m5: true}),
    });
    report = reply.report;
    for (const opt of strategy.options) opt.disabled = opt.hidden = !report.routing[opt.value];
    if (!report.routing[strategy.value]) strategy.value = "M4";
    const categories = new Set(report.summary.map(row => row.category));
    for (const option of comparisonCategory.options) option.disabled = !categories.has(option.value);
    if (!categories.has(comparisonCategory.value)) comparisonCategory.value = "all";
    product.replaceChildren(...report.products.map((row, index) =>
      new Option(`${row.product_id.replace(/^mvtec_ad\//, "")} · ${categoryNames[row.category]}`, index),
    ));
    renderReport();
    const filename = `factory-vision-${report.source}-${report.scenario}`;
    download(csvLink, "\uFEFF" + reply.summary_csv, "text/csv;charset=utf-8", `${filename}-summary.csv`);
    download(jsonLink, JSON.stringify(report, null, 2) + "\n", "application/json", `${filename}.json`);
    results.hidden = false;
    localizeText(status, () => t("{products} ürün · {strategies} strateji · {capacity} REVIEW bütçesi", {
      products: value(report.products.length), strategies: value(Object.keys(report.routing).length),
      capacity: percentage(report.config.review_capacity_ratio * 100),
    }));
  } catch (error) {
    localizeText(status, () => t(error.message));
  } finally {
    for (const input of [view, ...studyInputs]) input.disabled = false;
    runButton.disabled = source.disabled = scenario.disabled = languagePicker.disabled = false;
  }
}

form.addEventListener("submit", compare);
source.addEventListener("change", updateScenarios);
scenario.addEventListener("change", () => {
  results.hidden = true;
  report = null;
  clearDownloads();
  localizeText(status, () => t("Senaryo seçildi. Karşılaştırmayı çalıştır."));
});
strategy.addEventListener("change", showRoute);
product.addEventListener("change", showRoute);
comparisonCategory.addEventListener("change", showComparison);
previous.addEventListener("click", () => { product.selectedIndex--; showRoute(); });
next.addEventListener("click", () => { product.selectedIndex++; showRoute(); });
document.addEventListener("stationlanguagechange", () => {
  fmt = new Intl.NumberFormat(locale(), {maximumFractionDigits: 2});
  scoreFormat = new Intl.NumberFormat(locale(), {maximumSignificantDigits: 7});
  percentFormat = new Intl.NumberFormat(locale(), {style: "percent", maximumFractionDigits: 2});
  if (catalog) renderScenarios(scenario.value);
  if (report) renderReport();
});
window.addEventListener("pagehide", event => { if (!event.persisted) clearDownloads(); });

requestExperiment().then(sources => {
  catalog = sources;
  view.querySelector('[value="m5"]').disabled = !catalog.m5;
  source.querySelector('option[value="mvtec"]').disabled = !catalog.mvtec;
  source.value = catalog.mvtec ? "mvtec" : "demo";
  updateScenarios();
  if (!catalog.mvtec) localizeText(status, () => t("Yerel MVTec AD skorları bulunamadı. Sentetik demo kullanılabilir."));
  runButton.disabled = source.disabled = scenario.disabled = false;
}).catch(error => { localizeText(status, () => t(error.message)); });

// Archived measurements stay separate from the live simulator and its downloads.
(() => {
  const archive = JSON.parse(byId("report-snapshot").textContent);
  const picker = byId("experiment-view");
  const controls = byId("archive-controls");
  const output = byId("archive-data");
  const policies = ["M1", "M2", "M3", "M4", "M5"];
  const policyOptions = Object.fromEntries(policies.map(id => [id,id]));
  const state = {};
  const tr = (turkish, english) => locale() === "tr-TR" ? turkish : english;
  const unscored = () => tr("Skorsuz", "Unscored");
  const outcome = x => x === "ERROR" ? unscored() : x;
  const num = x => new Intl.NumberFormat(locale(), {maximumFractionDigits: 4}).format(x);
  const category = () => ({
    all: tr("Tüm ürünler", "All products"), bottle: tr("Şişe", "Bottle"),
    hazelnut: tr("Fındık", "Hazelnut"), metal_nut: tr("Metal somun", "Metal nut"),
  });
  const csv = [];
  function select(key, label, entries, initial) {
    const box = create("div");
    const input = create("select");
    input.id = "archive-" + key;
    const caption = create("label", label);
    caption.htmlFor = input.id;
    for (const [id, text] of Object.entries(entries)) input.add(new Option(text, id));
    input.value = Object.hasOwn(entries, state[key]) ? state[key] : initial;
    input.onchange = () => {
      state[key] = input.value;
      render(input.id);
    };
    box.append(caption, input);
    controls.append(box);
    return input.value;
  }

  function table(headers, rows, heading) {
    if (heading) output.append(create("h3", heading));
    const scroll = create("div", null, "table-scroll");
    const grid = create("table");
    grid.setAttribute("aria-label", heading || byId("archive-title").textContent);
    const head = grid.createTHead().insertRow();
    for (const text of headers) head.append(create("th", text));
    const body = grid.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      for (const text of values) {
        const cell = row.insertCell();
        cell.textContent = text;
        if (["PASS", "REJECT", "REVIEW"].includes(text)) cell.dataset.result = text;
      }
    }
    scroll.append(grid);
    output.append(scroll);
    csv.push([heading || byId("archive-title").textContent], headers, ...rows, []);
  }

  function describe(title, note) {
    byId("archive-title").textContent = title;
    byId("archive-note").textContent = tr("Kayıtlı deney", "Recorded experiment") + " · " + note;
  }

  function filterMode() {
    return select("filter", tr("Zemin etkisini azalt", "Background suppression"),
      {off: tr("Kapalı", "Off"), on: tr("Açık", "On")}, "on") === "on";
  }
  function quota() {
    return select("quota", tr("İnceleme kotası", "Review capacity"),
      {5:"5%", 10:"10%", 20:"20%"}, "10");
  }
  function scenarioKey(video = false) {
    const options = {
      nominal: tr("Normal bant", "Nominal"),
      tight_deadline: tr("Dar süre", "Short deadline"),
      increased_processing: tr("Uzun işlem", "Long processing"),
    };
    if (video) options.video = tr("Video kaydı", "Recorded video");
    const name = select(video ? "replay" : "scenario", tr("Senaryo", "Scenario"), options,
      video ? "video" : "tight_deadline");
    if (name === "video") return name;
    const q = quota();
    return name + (q === "10" ? "" : "-review-" + q + "pct");
  }

  function settings(key) {
    const short = key.startsWith("tight_deadline");
    const processing = short ? "45/80/95" : key.startsWith("increased_processing") ? "90/125/160" : "55/75/95";
    return (short ? "2 m/s · 24/39/54 cm · 85 ms" : "1 m/s · 30/45/60 cm · 120 ms")
      + tr(" geliş aralığı · İşlem ", " arrival interval · Processing ") + processing + " ms. ";
  }

  function videoResults() {
    const cats = category();
    const cat = select("product", tr("Ürün", "Product"), cats, "all");
    const source = select("clip-model", "Model", {video:tr("Hibrit","Hybrid"), fusionVideo:"FV Fusion"}, "video");
    const filtered = Number(filterMode());
    const itemsFor = group => archive[group][filtered].filter(r => cat === "all" || r.category === cat);
    const rows = itemsFor(source);
    const key = scenarioKey(true);
    const live = key === "video";
    const fusionClip = source !== "video";
    const replay = archive.m5[source][filtered];
    const actions = row => {
      const id = row.category + row.index;
      return [...row.outcomes[key], live ? replay.requests[id] : replay.outcomes[id][key]];
    };
    const labels = {normal: tr("Sağlam", "Normal"), anomalous: tr("Kırık / çatlak", "Fracture"), spot: tr("Leke", "Spot")};
    describe(tr("Video kararları", "Video decisions") + " · " + rows.length,
      (live ? tr("Kayıtlı süreler ve ilk kararlar. M5 için yalnızca skor talebi gösterilir. Kota ve son çıkış için bant senaryosu seçin.",
        "Recorded timings and initial decisions. M5 shows only the score request. Select a conveyor scenario for capacity and simulated exits.")
        : settings(key) + tr("Aynı skorlarla simülasyon. Kota her 12 ürünlük video için ayrı uygulanır.",
          "Simulation using recorded scores. Quotas apply separately per 12-item clip.")) +
      tr(" Leke hata hesabına katılmadı.", " The spot is excluded from error counts."));
    const videoPolicies = policies.map(p => live && p === "M5" ? tr("M5 · İlk karar","M5 · Initial request") : p);
    const name = fusionClip ? "FV Fusion" : tr("Hibrit","Hybrid");
    table(["Model",tr("Strateji","Strategy"),"PASS","REJECT","REVIEW",unscored(),
      live ? tr("Kusurlu → PASS","Defective → PASS") : tr("Kaçan kusur","Missed defects"),
      live ? tr("Sağlam → REJECT","Good → REJECT") : tr("Yanlış ret","False rejects")],
      videoPolicies.map((p,i)=>{
        const count = (d,l) => rows.filter(r=>actions(r)[i]===d && (!l || r.label===l)).length;
        return [name,p,count("PASS"),count("REJECT"),count("REVIEW"),count("ERROR"),
          count("PASS","anomalous"),count("REJECT","normal")];
      }));
    const times = live ? [tr("Gerekli (ms)","Required (ms)"),tr("Kalan (ms)","Remaining (ms)")] : [];
    table([tr("Ürün","Product"),tr("Kare","Frame"),tr("Etiket","Label"),...(fusionClip ? [tr("Skorsuz nedeni","Unscored reason")] : []),tr("Skor","Score"),tr("Eşik ± pay","Threshold ± margin"),...times,...videoPolicies],
      rows.map(r => [cats[r.category]+" "+r.index,r.frame,labels[r.label],...(fusionClip ? [({
          metal_bore_not_visible:tr("Merkez deliği bulunamadı","Bore not visible"),
          ambiguous_metal_edge:tr("Metal kenarı belirsiz","Ambiguous metal edge"),
        })[r.issue] || r.issue || "—"] : []),r.score == null ? "—" : num(r.score),
        num(r.threshold)+" ± "+num(r.delta),...(live ? [num(r.required),num(r.remaining)] : []),...actions(r).map(outcome)]),
      tr("Ürün bazında kararlar","Decisions by product"));
  }

  function routing(headers, rows, heading) {
    table([...headers,tr("Kaçan kusur","Missed defects"),tr("Yanlış ret","False rejects"),tr("Geç komut","Late commands"),
      "REVIEW",tr("Yedek ret","Fallback rejects"),unscored()],rows,heading);
  }
  function speed() {
    return select("speed",tr("Bant hızı","Belt speed"),
      Object.fromEntries(archive.speed.map(x => ["v"+x,num(x)+" m/s"])), "v2.5").slice(1);
  }
  function simulationResults() {
    const studies = {
      speed: tr("Bant hızı","Belt speed"), standard: tr("Referans senaryolar","Reference scenarios"),
      gap: tr("Ürün geliş aralığı","Arrival interval"), pitch: tr("Sabit ürün mesafesi","Fixed product spacing"),
      dist: tr("Ayırıcı konumu","Sorting distance"), rep: tr("20 tekrarda aralık","Range over 20 runs"),
      video: tr("Video skorlarıyla hız","Speed with video scores"),
    };
    const study = select("study",tr("Deney","Study"),studies,"speed");
    const clip = study === "video";
    const defaultName = clip ? tr("Hibrit","Hybrid") : "FV Academic";
    const version = select("simulation-model","Model",{base:defaultName, fusion:"FV Fusion"},"base");
    const fusion = version !== "base";
    const filtered = (fusion || clip) && filterMode();
    const d = fusion ? archive.models[version+Number(filtered)].simulation : archive.simulation;
    const method = fusion ? "FV Fusion" : defaultName;
    const fifth = clip ? archive.m5[fusion ? "fusionVideo" : "video"][Number(filtered)].speed
      : archive.m5.models[fusion ? version+Number(filtered) : "our_academic"];
    if (study === "standard") {
      const key = scenarioKey();
      describe(studies[study], "MVTec AD · 308 " + tr("ürün","products") + " · " + method + " · " + settings(key));
      routing([tr("Strateji","Strategy")],[...d[key],fifth[key]].map((r,i) => [policies[i],...r]));
      return;
    }
    const rule = select("rule",tr("Strateji","Strategy"),policyOptions,"M5");
    let keys = archive.speed, unit = "m/s", prefix = "", suffix = "", note = "120 ms";
    if (study === "speed") suffix = "_" + quota();
    if (clip) prefix = fusion ? "clip" : filtered ? "filtered" : "raw";
    if (study === "gap") { keys = [70,80,90,100,120]; prefix = study; unit = "ms"; note = "2 m/s"; }
    if (study === "pitch") { keys = [1,1.5,2,2.25,2.5,3]; prefix = study; note = "18 cm"; }
    if (study === "dist") { keys = [24,30,36]; prefix = study; unit = "cm"; note = num(2.5) + " m/s · 120 ms"; }
    if (study === "rep") { keys = [2,2.25,2.75,3.5]; prefix = study; note = "120 ms · min–max"; }
    describe(studies[study] + " · " + rule, (clip ? tr("36 ürün","36 products") : "MVTec AD · 308") + " · " + method +
      " · " + note + (suffix ? "" : " · 10% REVIEW"));
    const axis = study === "dist" ? tr("İlk ayırıcı", "First sorter") :
      study === "gap" ? tr("Geliş aralığı", "Arrival interval") : tr("Bant hızı", "Belt speed");
    routing([axis+" ("+unit+")"], keys.map(k => {
      const id = prefix+k+suffix;
      const row = rule === "M5" ? fifth[clip ? k : id] : d[id][policies.indexOf(rule)];
      return [num(k), ...row.map(x => Array.isArray(x) ? x.join("–") : x)];
    }));
  }

  function externalResults(names) {
    const product = select("external-product", tr("Ürün", "Product"), {
      hazelnut: tr("Kabuklu fındık", "In-shell hazelnut"),
      bottle: tr("Cam şişe ağzı", "Glass bottle mouth"),
      metal_nut: tr("Çakma somun", "Pronged tee nut"),
    }, "hazelnut");
    const source = archive.external[product];
    const filtered = select("external-filter",tr("Zemin etkisini azalt","Background suppression"),
      {off:tr("Kapalı","Off"),on:tr("Açık","On")},"off") === "on";
    const data = filtered ? source.filtered : source;
    const labelled = product === "hazelnut";
    const subset = labelled ? select("external-class", tr("Kaynak etiketi", "Source label"), {
      all: tr("Tümü", "All"), good: tr("Sağlam", "Good"), damaged: tr("Hasarlı", "Damaged"),
    }, "all") : "all";
    const details = {
      hazelnut: tr("Her fındıktan tek açı. Hasarlı sınıfı çatlak dışındaki kusurları da içerebilir.",
                   "One view per nut. The damaged class may include defects other than cracks."),
      bottle: tr("Dairesel ağız etiketi var. Kadraja sığmayan 12 alan dışarıda bırakıldı. Kaynakta açık lisans belirtilmemiş.",
                 "Circular openings. Twelve crops extending beyond the image were excluded. No open license specified."),
      metal_nut: tr("İki fotoğraftan altı ürün bölgesi. DIN 1624 ölçüleri doğrulanmadı.",
                    "Six product regions from two photos. DIN 1624 dimensions are unverified."),
    };
    const group = data.groups[subset];
    const title = tr("Harici görüntüler", "External images") + " · " + group.n;
    const note = details[product] + (labelled ? "" : tr(
      " Kusur etiketi yok. Tablo yalnızca karar dağılımını gösterir.",
      " No defect labels. Only the decision distribution is shown."));
    describe(title, note);
    if (filtered) {
      const missing = group.counts.camera[3];
      const warning = tr("FV Kamera bu grupta " + group.n + " ürünün " + missing + " tanesini puanlayamadı. Skorsuz ürünleri başarı saymayın.",
        "FV Camera could not score " + missing + " of " + group.n + " items in this group. Unscored items are not successes.");
      output.append(create("p",warning,"subtle"));
      csv.push([warning]);
    }
    const protocol = filtered ? tr(
      "Aynı kaynak alanına otomatik kırpma ve maske uygulandı. Yalnız filtreli profili olan modeller gösterilir. Kategori kontrolü, süre sınırı ve kota yok. Eşikler harici görüntülerle ayarlanmadı.",
      "Automatic cropping and masking on the same source regions. Only models with filtered profiles are shown. No category gate, deadlines, quotas or external tuning.") : tr(
      "Aynı ürün alanı · Zemin azaltma kapalı · Kategori kontrolü, süre sınırı ve kota yok. Eşikler harici verilerle ayarlanmadı.",
      "Same product region · Background suppression off · No category gate, deadline or quota. No tuning on external data.");
    const methods = Object.keys(group.counts).filter(id => !retiredFusion.has(id));
    const externalNames = {...names, academic:names.our_academic, camera:names.our_camera, hybrid:tr("Hibrit","Hybrid")};
    const modelName = id => externalNames[id] ?? id;
    csv.push([note], [protocol]);
    table(["Model", "PASS", "REVIEW", "REJECT", unscored()],
      methods.map(id => [modelName(id), ...group.counts[id]]));
    if (labelled && subset === "all") {
      const {good, damaged} = data.groups;
      table(["Model", tr("Hasarlı → PASS", "Damaged → PASS") + " / " + damaged.n,
        tr("Sağlam → REJECT", "Good → REJECT") + " / " + good.n,
        tr("Puanlanan", "Scored"), "AUROC"],
        methods.map(id => [modelName(id), damaged.counts[id][0], good.counts[id][2],
          group.n - group.counts[id][3], data.auc[id] == null ? "—" : num(data.auc[id])]),
        tr("Etiket kontrolü · AUROC yalnızca puanlı ürünlerde", "Label check · AUROC on scored items only"));
    }
    if (labelled && subset === "damaged" && !filtered) {
      const selected = select("external-view",tr("Ayrıntı modeli","Detail model"),
        Object.fromEntries(methods.map(id=>[id,modelName(id)])),"hybrid");
      const view = data.views[selected];
      const marks = [
        tr("Kırık veya çatlak benzeri iz", "Possible chip or crack"),
        tr("Delik benzeri açıklık", "Hole-like opening"),
        tr("İç yüzey görünümü", "Exposed interior"),
        tr("Leke veya renk farkı", "Spot or colour difference"),
        tr("Kenar ayrılması", "Edge separation"),
        tr("Türü belirsiz", "Unclear"),
      ];
      table([tr("Görünüm","Appearance"),"PASS","REVIEW","REJECT",unscored()],
        view.visual.map((row,i)=>[marks[i],...row]),modelName(selected)+tr(" · Görsel ön inceleme"," · Visual assessment"));
      table([tr("Görüş","View"),"PASS","REVIEW","REJECT",unscored()],
        [[tr("İlk açı","First view"),...view.first],[tr("İkinci açı","Second view"),...view.second]],
        modelName(selected)+tr(" · Hibritin PASS verdiği 279 hasarlı ürün"," · 279 damaged items passed by Hybrid"));
      const caveat = tr(
        "Görünümler kaynak etiketi değildir. İlk karede Hibrit ile PASS alan her ürün için diğer dokuz açıdan koyu nokta kontrastı en yüksek olanı ayrıca puanlandı. İkinci açı ana sonuca dahil edilmedi.",
        "These visual groups are estimates. Each Hybrid PASS was rescored on the remaining view with the strongest dark spot contrast. This follow-up is excluded from the main results.");
      output.append(create("p", caveat, "subtle"));
      csv.push([caveat]);
    }
    if (subset === "all") {
      const reasons = {
  risk_pass: "Risk sınırının altında", risk_reject: "Risk sınırında veya üzerinde",
  fallback_deadline_missed: "Son ret süresi aşıldı", rejector_busy: "Aktüatör meşgul",
        frame_no_product: tr("Ürün bulunamadı","No product"),
        frame_not_isolated: tr("Ürün ayrılamadı","Product not isolated"),
        bottle_rim_low_contrast: tr("Şişe ağzı kontrastı düşük","Low rim contrast"),
        ambiguous_shell_opening: tr("Kabuk açıklığı belirsiz","Ambiguous shell opening"),
        surface_not_visible: tr("Yüzey seçilemedi","Surface not visible"),
        bottle_rim_obscured: tr("Şişe ağzı örtülü veya parlama var","Obscured rim or glare"),
        metal_bore_not_visible: tr("Merkez deliği bulunamadı","Bore not visible"),
      };
      const issues = Object.entries(data.visibleIssues || {}).map(([k,n]) => (reasons[k] || k) + " (" + n + ")");
      const missing = methods.reduce((sum,id) => sum + group.counts[id][3], 0);
      const summary = [tr("Gösterilen modellerde toplam skorsuz işlem","Unscored attempts for displayed models"), missing, ...issues];
      output.append(create("p", summary.join(" · ")));
      csv.push(summary);
    }
    output.append(create("p", protocol, "subtle"));
    const sources = create("p", tr("Kaynaklar · ", "Sources · "));
    for (const [i, [name, url]] of source.sources.entries()) {
      const link = create("a", name);
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      if (i) sources.append(" · ");
      sources.append(link);
      csv.push([name, url]);
    }
    output.append(sources);
  }

  const retiredFusion = new Set(["fixed", "prior", "equal"]);

  function modelResults() {
    const studies = {
      details: tr("FV Fusion · Kusur türüne göre","FV Fusion · By defect type"),
      station: tr("FV Fusion · İstasyon tekrarı","FV Fusion · Station replay"),
      category: tr("Genel kusur tespiti","General defect detection"),
      fractures: tr("Kırık ve çatlak","Fractures"),
      external: tr("Harici görüntüler", "External images"),
      camera_test: tr("Kamera çekimleri","Camera captures"),
      previous_pass_test: tr("Önceden PASS alanlar","Historical passes"),
      routing: tr("M1–M5 simülasyonu","M1–M5 simulation"),
      speed: tr("Bant hızı","Belt speed"),
    };
    const study = select("model-study",tr("Test grubu","Test set"),studies,"category");
    const names = {official_patchcore:"PatchCore",padim:"PaDiM",our_academic:"FV Academic",our_camera:tr("FV Kamera","FV Camera"),
      fusion:"FV Fusion", matched:tr("FV Kamera · aynı kırpım","FV Camera · matched crop"),
      hyb0:tr("Hibrit · filtresiz","Hybrid · unfiltered"),hyb1:tr("Hibrit · filtreli","Hybrid · filtered"),
      masked:tr("FV Kamera + maske","FV Camera + mask")};
    for (const id of ["fusion","matched"]) {
      names[id+"0"]=names[id]+tr(" · filtresiz"," · unfiltered");
      names[id+"1"]=names[id]+tr(" · filtreli"," · filtered");
    }
    if (study === "external") return externalResults(names);
    const model = "Model";
    const decisionColumns = ["PASS","REVIEW","REJECT",unscored()];
    const fusionNote = tr("FV Fusion, Hibrit ve FV Kamera skorlarını birleştirir. REVIEW, tamamlanmış inceleme anlamına gelmez.",
      "FV Fusion combines Hybrid and FV Camera scores. REVIEW does not imply completed inspection.");
    if (study === "details") {
      const cat = select("category",tr("Ürün","Product"),category(),"all");
      const i = Number(filterMode());
      const groups = archive.models["fusion"+i].details[cat];
      const [hybridMs, fusionMs] = archive.models["fusion"+i].timeMs[cat];
      const labels = {good:"Sağlam", bent:"Eğilme", broken_large:"Büyük kırık", broken_small:"Küçük kırık",
        color:"Renk", contamination:"Kirlenme", crack:"Çatlak", cut:"Kesik", flip:"Ters duruş",
        hole:"Delik", print:"Baskı", scratch:"Çizik"};
      describe(studies[study], "MVTec AD · " + fusionNote);
      table([tr("Hibrit","Hybrid"),"FV Fusion"],[[num(hybridMs),num(fusionMs)]],
        tr("Ortalama puanlama süresi (ms) · Sistem yükü değişti, simülasyon sabit süreler kullanır",
           "Mean scoring time (ms) · Host load varied, simulations use preset times"));
      table([tr("Etiket","Label"),model,...decisionColumns],Object.entries(groups).flatMap(([label,pair]) =>
        pair.map((row,j)=>[tr(labels[label] || label,label),[tr("Hibrit","Hybrid"),"FV Fusion"][j],...row])));
      return;
    }
    const fusionId = "fusion" + Number(select("fusion-filter",
      tr("FV Fusion · Zemin etkisini azalt","FV Fusion · Background suppression"),
      {off:tr("Kapalı","Off"),on:tr("Açık","On")},"on") === "on");
    const entries = Object.entries(archive.models).filter(([id]) =>
      !retiredFusion.has(id.replace(/[01]$/, "")) && (!id.startsWith("fusion") || id === fusionId));
    if (study === "routing" || study === "speed") {
      const key = study === "routing" ? scenarioKey() : speed();
      const rule = select("model-rule",tr("Strateji","Strategy"),{all:tr("Tümü","All"),...policyOptions},"M5");
      describe(studies[study],"MVTec AD · 308 " + tr("ürün. Hibrit yalnızca kırık ve çatlağa odaklanır.","products. Hybrid targets fractures only.") +
        (study === "speed" ? " · 120 ms · 10% REVIEW" : " " + settings(key)));
      routing([model,tr("Strateji","Strategy")],entries.filter(([,a]) => a.sim?.[key]).flatMap(([id,a]) =>
        [...a.sim[key], archive.m5.models[id][key]].flatMap((row,i) => rule === "all" || policies[i] === rule ? [[names[id],policies[i],...row]] : [])));
      return;
    }
    const cats = category();
    if (study === "fractures") delete cats.metal_nut;
    if (study === "previous_pass_test") delete cats.bottle;
    const cat = select("category",tr("Ürün","Product"),cats,"all");
    const rows = entries.filter(([,a]) => a[study]).map(([id,a]) => [names[id],...a[study][cat]]);
    if (study === "category") {
      const [positive,negative] = {all:[226,82],bottle:[63,20],hazelnut:[70,40],metal_nut:[93,22]}[cat];
      const total = positive + negative;
      describe(studies[study],"MVTec AD · "+positive+tr(" kusurlu, "," defective, ")+negative+tr(" sağlam · Tek eşik, REVIEW yok. Skorsuz ürünler doğruluğu düşürür. Yakalama ve AUROC yalnız puanlı ürünlerde hesaplanır."," normal · Single threshold, no REVIEW. Unscored items reduce accuracy. Recall and AUROC use scored items only."));
      table([model,tr("Doğruluk","Accuracy"),tr("Yakalama","Recall"),tr("Kaçan kusur","Missed defects"),tr("Yanlış ret","False rejects"),unscored(),"AUROC",tr("Ort. süre","Mean time")],
        rows.map(([name,fn,fp,auc,time,errors=0,unscoredDefects=0]) => [name,percentage(100*(total-fn-fp-errors)/total),percentage(100*(positive-unscoredDefects-fn)/(positive-unscoredDefects)),
          fn,fp,errors,percentage(100*auc),value(time)+" ms"]));
      table([model,...decisionColumns],entries.filter(([id])=>/^(hyb|fusion|matched)[01]$/.test(id))
        .map(([id,a])=>[names[id],...a.test[cat]]),tr("İnceleme aralığıyla kararlar","Decisions with review band"));
      const results = entries.filter(([,a])=>a.details);
      table([model,tr("Kusurlu → PASS","Defective → PASS"),tr("Sağlam → REJECT","Normal → REJECT"),
        tr("Kusurlu → REVIEW","Defective → REVIEW"),unscored()],
        results.flatMap(([id,a]) => (id.startsWith("fusion") ? [0,1] : [1]).map(j => {
          const groups = a.details[cat];
          const defects = Object.entries(groups).filter(([key])=>key!=="good").map(([,pair])=>pair[j]);
          const sum = col => defects.reduce((total,row)=>total+row[col],0);
          return [names[j ? id : id.replace("fusion","hyb")],sum(0),groups.good[j][2],sum(1),sum(3)+groups.good[j][3]];
        })),tr("Süre ve kota öncesi","Before deadlines and quotas"));
      output.append(create("p",fusionNote,"subtle"));
      csv.push([fusionNote]);
    } else {
      const count = rows[0].slice(1).reduce((a,b)=>a+b,0);
      describe(studies[study]+" · "+count,study === "station" ?
        tr("Kategori kontrolü ve otomatik kırpma açık. Süre öncesi kararlar. Kamera gruplarıyla örtüşür.",
           "Category gate and automatic cropping enabled. Decisions before deadlines. Overlaps camera groups.") : study === "fractures" ?
        tr("MVTec AD · Somunda çatlak etiketi yok. Süre ve kota uygulanmadı.","MVTec AD · No nut fracture labels. No deadlines or quotas.") :
        tr("Kamera arşivi · Görsel ön değerlendirme. Skorsuz kayıtlar ayrı sayılır.","Camera archive · Visual assessment. Unscored records counted separately."));
      table([model,"PASS","REVIEW","REJECT",unscored()],rows);
    }
  }

  function render(focus) {
    const live = ["live","m5"].includes(picker.value);
    byId("live-experiment").hidden = !live;
    byId("archive").hidden = live;
    if (live) return;
    csv.length = 0;
    controls.replaceChildren();
    output.replaceChildren();
    ({video: videoResults, simulation: simulationResults, models: modelResults})[picker.value]();
    if (picker.value === "models" && !["external","details","station"].includes(byId("archive-model-study").value)) {
      const note = tr(
        "FV Kamera, hibrit kapalıyken kamera PatchCore skorunu ve MVTec doğrulama eşiklerini kullanır.",
        "FV Camera uses camera PatchCore scores with hybrid mode off and MVTec validation thresholds."
      ) + (["camera_test", "previous_pass_test"].includes(byId("archive-model-study").value)
        ? tr(" Maskeli satırda istasyonun filtreli eşikleri kullanılır. Kamera kırpımları kategori kontrolünden geçirilmez.",
             " The masked row uses the station's filtered thresholds. Camera crops bypass the category check.")
        : "");
      byId("archive-note").textContent += " " + note;

    }
    if (picker.value === "simulation" || ["routing","speed"].includes(byId("archive-model-study")?.value)) {
      byId("archive-note").textContent += tr(
        " M5, REVIEW mümkün olmadığında FV Academic için sabit doğrulama sınırını, diğer profiller için kendi ret eşiğini kullanır.",
        " When REVIEW is unavailable, M5 uses the frozen validation cutoff for FV Academic and each other profile’s own rejection threshold.");
    }
    if (focus) byId(focus)?.focus({preventScroll:true});
  }
  byId("archive-csv").onclick = event => {
    const link = event.currentTarget;
    const filters = [...controls.querySelectorAll("select")].map(x => [x.labels[0].textContent,x.selectedOptions[0].textContent]);
    const content = [...filters,[byId("archive-note").textContent],...csv].map(row => row.map(v => '"' + String(v).replaceAll('"','""') + '"').join(";")).join("\r\n");
    const url = URL.createObjectURL(new Blob(["\uFEFF",content],{type:"text/csv;charset=utf-8"}));
    link.href = url;
    link.download = "factory-vision-" + picker.value + ".csv";
    setTimeout(() => URL.revokeObjectURL(url),30000);
  };
  picker.onchange = () => {
    const study = view.value === "m5";
    source.parentElement.hidden = study;
    for (const node of form.querySelectorAll("[data-study]")) node.hidden = !study;
    strategy.value = "M5";
    if (catalog && ["live","m5"].includes(view.value)) {
      if (study) source.value = "mvtec";
      updateScenarios();
      if (study && catalog.m5.some(x => x.id === "tight_deadline")) scenario.value = "tight_deadline";
    }
    render();
  };
  for (const input of studyInputs) input.onchange = () => scenario.dispatchEvent(new Event("change"));
  document.addEventListener("stationlanguagechange", () => render());
  render();
})();
