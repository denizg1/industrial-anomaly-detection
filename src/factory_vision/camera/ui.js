"use strict";

const byId = id => document.getElementById(id);

function create(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function renderDetails(id, entries) {
  byId(id).replaceChildren(...entries.map(([label, value]) => {
    const pair = create("div");
    pair.append(create("dt", label), create("dd", value));
    return pair;
  }));
}

async function expectOk(response, fallback = "İstek tamamlanamadı.") {
  if (!response.ok) {
    const body = await response.json();
    throw new Error(body.error || fallback);
  }
  return response;
}

async function requestJSON(url, options, fallback) {
  const response = await expectOk(await fetch(url, options), fallback);
  return response.json();
}
