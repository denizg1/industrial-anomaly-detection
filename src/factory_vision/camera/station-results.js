"use strict";

function decisionBadge(element, decision) {
  element.textContent = decision;
  element.className = `decision ${decision.toLowerCase()}`;
}

function updateEvidenceModel() {
  const data = evidenceData;
  evidenceCompare.disabled = !data?.model_id || Boolean(data.frame_issue) || data.model_id !== activeModel()?.model_id;
  if (data?.frame_issue) localizeText(evidenceStatus, () => t(frameIssues[data.frame_issue] || data.frame_issue));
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
    byId(`evidence-${name}-panel`).removeAttribute("aria-current");
  }
  try {
    const base = `/api/captures/${productId}/evidence`;
    const reply = await fetch(base);
    if (reply.status === 404) return;
    const data = await (await expectOk(reply)).json();
    if (evidenceId !== productId) return;
    evidenceData = data;
    for (const stage of ["first", "selected"]) {
      byId(`evidence-${stage}`).src = `${base}/${stage}`;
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
    const caption = t("{label} · Kare {frame} · Çekim +{offset} ms · Kalite {quality}", {
      label, frame: frame.frame, offset: number(frame.offset_ms), quality: number(frame.quality),
    });
    byId(`evidence-${stage}-caption`).textContent = frame.glare_fraction == null ? caption
      : `${caption} · ${t("Parlak alan {ratio}", {
        ratio: new Intl.NumberFormat(locale(), {style: "percent", maximumFractionDigits: 1}).format(frame.glare_fraction),
      })}`;
  }
  const summary = [
    t("{id} · {reason} · {count} aday", {
      id: evidenceId.slice(0, 10), reason: t(selectionReasons[data.selection_reason]), count: number(data.candidate_count),
    }),
    t(data.foreground_mask_profile === "aligned_bottle" ? "Şişe ağzı · Zemin filtresi {state} · {decision} · Skor {score}"
      : "Zemin filtresi {state} · {decision} · Skor {score}", {
      state: data.foreground ? t("açık") : t("kapalı"), decision: data.decision, score: number(data.score),
    }),
    t(data.decision_budget_start === "processing_turn" ? "İşlem sırası geldiğinde ürün bütçesi {time} ms"
      : "Kare seçildiğinde sanal ayırmaya {time} ms", {time: number(data.remaining_at_selection_ms)}),
    t(data.timing_clock === "video" ? "Video zamanında kare seçimi +{time} ms" : "Model işlemine başlama +{time} ms",
      {time: number(data.selection_ms)}),
    t("İşlem ve güvenlik payından sonra {time} ms", {time: number(data.remaining_after_reserve_ms)}),
  ];
  if (data.routing) {
    const r = data.routing;
    const gates = ["primary_reject","review","fallback_reject"];
    const label = key => t(labels[key] || key);
    if (r.actual_output === "ERROR") summary.push(t("Skorsuz kayıt. REVIEW çıkışına ulaşmadı ve kota tüketmedi."));
    summary.unshift(r.strategy, t("İlk karar") + " " + (r.decision || "ERROR"),
      t("Komut") + " " + (r.commands.map(label).join(" → ") || "—"),
      t("Sanal çıkış") + " " + r.actual_output,
      t("Kalan REVIEW hakkı") + " " + r.slots_before + " → " + r.slots_after,
      ...r.routing_reasons.map(label),
      t("Süre payı") + " " + gates.map(g => label(g) + " " + number(r.slack_ms[g]) + " ms").join(" / "));
  }
  if (data.decision_budget_start === "position") {
    summary.push(t("Sırada bekleme {queue} ms · İşleme başlarken kalan {time} ms", {
      queue: number(data.queue_ms), time: number(data.remaining_at_turn_ms),
    }));
  }
  if (data.frame_budget_ms != null) {
    summary.push(t("Kare toplama bütçesi {budget} ms · Ürün başına işlem payı {reserve} ms · Sıradaki ürün {count}", {
      budget: number(data.frame_budget_ms), reserve: number(data.processing_reserve_per_product_ms),
      count: number(data.queued_products),
    }));
  }
  if (data.selection_ms > 0 && data.first.frame === data.selected.frame) {
    summary.push(t("Bekleme sonunda ilk uygun kare seçildi."));
  }
  if (data.rim_checks) {
    summary.push(t("Halka kontrolü {time} ms · Elenen kare {count}", {
      time: number(data.quality_check_ms), count: data.rim_checks.filter(check => check.issue).length,
    }));
  }
  if (data.rim_retry) {
    summary.push(t(data.rim_retry.attempted ? "Yedek kare de işlendi." : "Yedek kare için süre yetersiz."));
  }
  byId("evidence-summary").textContent = summary.join(" · ");
}

function playBeltEvidence() {
  if (!evidenceData) return;
  clearTimeout(evidenceTimer);
  const first = byId("evidence-first-panel");
  const selected = byId("evidence-selected-panel");
  first.setAttribute("aria-current", "step");
  selected.removeAttribute("aria-current");
  const pause = Math.max(180, evidenceData.selection_ms - evidenceData.first.offset_ms);
  evidenceTimer = setTimeout(() => {
    first.removeAttribute("aria-current");
    selected.setAttribute("aria-current", "step");
  }, pause);
}

async function compareBeltEvidence() {
  const productId = evidenceId;
  const profile = profileQuery();
  evidenceCompare.disabled = true;
  localizeText(evidenceStatus, () => t("Kayıtlı kareler tekrar puanlanıyor…"));
  try {
    const {comparison} = await requestJSON(`/api/captures/${productId}/evidence/compare?${profile}`, {method: "POST"});
    if (productId !== evidenceId || profile !== profileQuery()) return;
    evidenceComparison = comparison;
    renderEvidenceComparison();
    localizeText(evidenceStatus, () => t("Çevrimdışı karşılaştırma. Kalan süre, kayıt sırasında ölçülen aynı model süresiyle hesaplanır."));
  } catch (error) {
    if (productId === evidenceId && profile === profileQuery()) localizeText(evidenceStatus, () => t(error.message));
  } finally {
    if (productId === evidenceId && profile === profileQuery()) evidenceCompare.disabled = false;
  }
}

function renderEvidenceComparison() {
  byId("evidence-rows").replaceChildren(...evidenceComparison.map(item => {
    const row = create("tr");
    for (const value of [item.frame === "first" ? t("İlk uygun") : t("Seçilen"),
      t(item.foreground ? "Azaltıldı" : "Kapalı"),
      number(item.score), `${number(item.tau)} ± ${number(item.delta)}`, item.decision, number(item.remaining_ms)]) {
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
  byId("result").hidden = false;
  for (const button of beltProducts.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.productId === row.product_id));
  }
  decisionBadge(byId("result-decision"), row.decision);
  byId("product").textContent = `${t(labels[row.category])} · ${row.product_id.slice(0, 10)}`;
  const metrics = [
    [t("Anomali skoru"), number(row.score)],
    ["Model", row.model_id || "—"],
    [t("Eşik"), thresholdNumber(row.tau)],
    [t("REVIEW payı"), thresholdNumber(row.delta)],
    [t("Sabit eşik kararı"), row.baseline_decision],
    [t("Karar nedeni"), t(frameIssues[row.error_detail] || labels[row.reason] || row.reason || "")],
    [t("Kare alımı"), `${number(row.acquisition_ms)} ms`],
    [t("Model süresi"), row.inference_ms === null ? "—" : `${number(row.inference_ms)} ms`],
    [t(row.source === "video" ? "Ölçülen karar süresi" : "Görüntüden karara"), `${number(row.decision_ms)} ms`],
    [t("Gereken / kalan süre"), `${number(row.required_ms)} / ${number(row.remaining_ms)} ms`],
  ];
  renderDetails("result-metrics", metrics);
  const error = byId("result-error");
  error.textContent = row.error_detail === "model_unavailable" ? t("Analiz modeli yüklenmedi.")
    : t(frameIssues[row.error_detail] || row.error_detail || "");
  error.hidden = !error.textContent || Boolean(frameIssues[row.error_detail]);
  const image = byId("result-image");
  const analyzed = byId("result-analysis");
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
    inspectionHistory = await requestJSON("/api/results");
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
    byId(`count-${name.toLowerCase()}`).textContent = number(counts[name]);
  }
  localizeText(historyStatus, () => records.length ? t("Son {count} kayıt", {count: number(records.length)})
    : t("Henüz inceleme kaydı yok."));
  byId("history-table").hidden = !records.length;
  byId("history-rows").replaceChildren(...records.map(row => {
    const tr = create("tr");
    const values = [
      row.product_id.slice(0, 10), new Date(row.inspected_at).toLocaleString(locale()),
      t(labels[row.category]), t(labels[row.source]), number(row.score), row.decision,
      `${number(row.decision_ms)} ms`,
    ];
    for (const [index, value] of values.entries()) {
      const cell = tr.insertCell();
      if (index === 5) {
        const badge = create("span");
        decisionBadge(badge, value);
        cell.append(badge);
      } else {
        cell.textContent = value;
      }
    }
    const detail = create("button", t("Aç"));
    detail.setAttribute("aria-label", t("{id} incelemesini aç", {id: row.product_id.slice(0, 10)}));
    detail.addEventListener("click", () => {
      showResult(row);
      byId("result").scrollIntoView({block: "nearest"});
    });
    tr.insertCell().append(detail);
    return tr;
  }));
}
