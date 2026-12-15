"use strict";

const {t, locale, picker: languagePicker, message: localizeText} = stationLanguage;

const byId = id => document.getElementById(id);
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
const reasons = {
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
  ["Başarılı REVIEW (MRR)", "successful_review_count", "manual_review_rate_pct"],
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

function create(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Deney çalıştırılamadı.");
  return body;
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
  const scenarios = catalog[source.value];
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
    [t("Karar nedeni"), route.decision_reasons.map(reason => t(reasons[reason] || reason)).join(" · ")],
    [t("Nihai çıkış"), route.actual_output],
    ["Fallback REJECT", route.fallback_reason
      ? `${t(reasons[route.fallback_reason])} · ${t(commands[route.fallback_command])}` : t("Yok")],
  ];
  byId("experiment-product-details").replaceChildren(...details.map(([label, content]) => {
    const pair = create("div");
    pair.append(create("dt", label), create("dd", content));
    return pair;
  }));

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
  showComparison();
  showRoute();
}

async function compare(event) {
  event.preventDefault();
  runButton.disabled = source.disabled = scenario.disabled = languagePicker.disabled = true;
  results.hidden = true;
  report = null;
  localizeText(status, () => t("Dört strateji aynı girdilerle çalıştırılıyor…"));
  clearDownloads();
  try {
    const reply = await request("/api/experiments", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source: source.value, scenario: scenario.value}),
    });
    report = reply.report;
    const categories = new Set(report.summary.map(row => row.category));
    for (const option of comparisonCategory.options) option.disabled = !categories.has(option.value);
    if (!categories.has(comparisonCategory.value)) comparisonCategory.value = "all";
    product.replaceChildren(...report.products.map((row, index) =>
      new Option(`${row.product_id.slice(0, 16)} · ${categoryNames[row.category]}`, index),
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

request("/api/experiments").then(sources => {
  catalog = sources;
  source.querySelector('option[value="mvtec"]').disabled = !catalog.mvtec;
  source.value = catalog.mvtec ? "mvtec" : "demo";
  updateScenarios();
  if (!catalog.mvtec) localizeText(status, () => t("Yerel MVTec AD skorları bulunamadı. Sentetik demo kullanılabilir."));
  runButton.disabled = source.disabled = scenario.disabled = false;
}).catch(error => { localizeText(status, () => t(error.message)); });
