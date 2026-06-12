// fastboard application logic.
"use strict";

const state = {
  runs: [],                 // [{name, start_time}]
  runColor: new Map(),
  enabled: new Set(),       // enabled run names
  tags: { scalars: {}, histograms: {}, images: {}, audio: {}, text: {} },
  hparams: {},
  tab: location.hash.replace("#", "") || "scalars",
  generation: -1,
  cards: [],                // live card objects with .refresh()
  firstLoad: true,
};

const settings = Object.assign(
  {
    smoothing: 0.6,
    xType: "step",
    logY: false,
    theme: "light",
    autoReload: true,
    tagRegex: "",
    runRegex: "",
    pinned: [],             // ["kind|tag|run"]
    disabledRuns: [],
  },
  JSON.parse(localStorage.getItem("fastboard-settings") || "{}")
);

function saveSettings() {
  settings.disabledRuns = state.runs.map((r) => r.name).filter((n) => !state.enabled.has(n));
  localStorage.setItem("fastboard-settings", JSON.stringify(settings));
}

const $ = (sel) => document.querySelector(sel);
const api = (path) => fetch(path).then((r) => (r.ok ? r.json() : Promise.reject(r.status)));

const TABS = [
  { id: "scalars", label: "Scalars" },
  { id: "images", label: "Images" },
  { id: "audio", label: "Audio" },
  { id: "distributions", label: "Distributions" },
  { id: "histograms", label: "Histograms" },
  { id: "text", label: "Text" },
  { id: "hparams", label: "HParams" },
];

function tabHasData(id) {
  const t = state.tags;
  switch (id) {
    case "scalars": return Object.keys(t.scalars).length > 0;
    case "images": return Object.keys(t.images).length > 0;
    case "audio": return Object.keys(t.audio).length > 0;
    case "distributions":
    case "histograms": return Object.keys(t.histograms).length > 0;
    case "text": return Object.keys(t.text).length > 0;
    case "hparams": return Object.keys(state.hparams).length > 0;
    default: return false;
  }
}

// ---------- data loading ----------

async function loadMeta() {
  const [runs, tags, hparams] = await Promise.all([
    api("/api/runs"),
    api("/api/tags"),
    api("/api/hparams"),
  ]);
  state.runs = runs;
  state.tags = tags;
  state.hparams = hparams;
  runs.forEach((r, i) => state.runColor.set(r.name, fbColor(i)));
  if (state.firstLoad) {
    const disabled = new Set(settings.disabledRuns);
    runs.forEach((r) => { if (!disabled.has(r.name)) state.enabled.add(r.name); });
    state.firstLoad = false;
  } else {
    // newly appeared runs start enabled
    const known = new Set(settings.disabledRuns);
    runs.forEach((r) => { if (!state.enabled.has(r.name) && !known.has(r.name)) state.enabled.add(r.name); });
  }
}

function startTimes() {
  const m = {};
  state.runs.forEach((r) => (m[r.name] = r.start_time));
  return m;
}

function enabledRuns() {
  let names = state.runs.map((r) => r.name).filter((n) => state.enabled.has(n));
  return names;
}

function visibleRuns() {
  let names = state.runs.map((r) => r.name);
  if (settings.runRegex) {
    try {
      const re = new RegExp(settings.runRegex, "i");
      names = names.filter((n) => re.test(n));
    } catch (e) { /* invalid regex: show all */ }
  }
  return names;
}

// ---------- sidebar ----------

function renderRunList() {
  const ul = $("#run-list");
  ul.innerHTML = "";
  const visible = visibleRuns();
  for (const name of visible) {
    const li = document.createElement("li");
    const on = state.enabled.has(name);
    li.className = on ? "" : "off";
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = state.runColor.get(name);
    li.appendChild(sw);
    li.appendChild(document.createTextNode(name));
    li.title = name;
    li.onclick = () => {
      if (state.enabled.has(name)) state.enabled.delete(name);
      else state.enabled.add(name);
      saveSettings();
      renderRunList();
      rebuildDashboard();
    };
    ul.appendChild(li);
  }
  $("#run-count").textContent = `(${enabledRuns().length}/${state.runs.length})`;
}

// ---------- tabs ----------

function renderTabs() {
  const nav = $("#tabs");
  nav.innerHTML = "";
  for (const t of TABS) {
    const b = document.createElement("button");
    b.textContent = t.label;
    b.disabled = !tabHasData(t.id);
    b.className = state.tab === t.id ? "active" : "";
    b.onclick = () => {
      state.tab = t.id;
      location.hash = t.id;
      renderTabs();
      rebuildDashboard();
    };
    nav.appendChild(b);
  }
  // If current tab is empty but another isn't, jump to the first non-empty.
  if (!tabHasData(state.tab)) {
    const first = TABS.find((t) => tabHasData(t.id));
    if (first && first.id !== state.tab) {
      state.tab = first.id;
      location.hash = first.id;
      renderTabs();
    }
  }
}

// ---------- dashboard ----------

function tagMatchesFilter(tag) {
  if (!settings.tagRegex) return true;
  try {
    return new RegExp(settings.tagRegex, "i").test(tag);
  } catch (e) {
    return true;
  }
}

// tags map: {run: [tags]} restricted to enabled runs → Map(tag → [runs])
function collectTags(byRun) {
  const m = new Map();
  for (const run of enabledRuns()) {
    for (const tag of byRun[run] || []) {
      if (!tagMatchesFilter(tag)) continue;
      if (!m.has(tag)) m.set(tag, []);
      m.get(tag).push(run);
    }
  }
  return m;
}

function groupOf(tag) {
  const i = tag.indexOf("/");
  return i === -1 ? tag : tag.slice(0, i);
}

function pinKey(kind, tag, run) { return `${kind}|${tag}|${run || ""}`; }
function isPinned(key) { return settings.pinned.includes(key); }
function togglePin(key) {
  const i = settings.pinned.indexOf(key);
  if (i >= 0) settings.pinned.splice(i, 1);
  else settings.pinned.push(key);
  saveSettings();
  rebuildDashboard();
}

function rebuildDashboard() {
  state.cards = [];
  const dash = $("#dashboard");
  dash.innerHTML = "";
  hideTooltip();
  const empty = $("#empty-state");

  let entries = []; // [{group, tag, key, make}]

  const addPerTagCards = (byRun, makeCard, kind) => {
    for (const [tag, runs] of collectTags(byRun)) {
      entries.push({ group: groupOf(tag), tag, key: pinKey(kind, tag), make: () => makeCard(tag, runs) });
    }
  };
  const addPerRunTagCards = (byRun, makeCard, kind) => {
    for (const [tag, runs] of collectTags(byRun)) {
      for (const run of runs) {
        entries.push({ group: groupOf(tag), tag, key: pinKey(kind, tag, run), make: () => makeCard(tag, run) });
      }
    }
  };

  switch (state.tab) {
    case "scalars": addPerTagCards(state.tags.scalars, makeScalarCard, "scalars"); break;
    case "images": addPerRunTagCards(state.tags.images, makeImageCard, "images"); break;
    case "audio": addPerRunTagCards(state.tags.audio, makeAudioCard, "audio"); break;
    case "histograms": addPerRunTagCards(state.tags.histograms, makeHistogramCard, "histograms"); break;
    case "distributions": addPerRunTagCards(state.tags.histograms, makeDistributionCard, "distributions"); break;
    case "text": addPerRunTagCards(state.tags.text, makeTextCard, "text"); break;
    case "hparams": renderHParams(dash); empty.hidden = true; return;
  }

  empty.hidden = entries.length > 0;

  // Pinned group first, then groups alphabetically.
  const pinned = entries.filter((e) => isPinned(e.key));
  if (pinned.length) renderGroup(dash, "★ Pinned", pinned, false);

  const groups = new Map();
  for (const e of entries) {
    if (!groups.has(e.group)) groups.set(e.group, []);
    groups.get(e.group).push(e);
  }
  for (const [name, list] of groups) {
    renderGroup(dash, name, list, false);
  }
}

function renderGroup(dash, title, entries, collapsed) {
  const g = document.createElement("div");
  g.className = "tag-group" + (collapsed ? " collapsed" : "");
  const h = document.createElement("h2");
  h.innerHTML = `<span class="chev">▼</span> ${escapeHtml(title)} <span class="count">${entries.length}</span>`;
  h.onclick = () => g.classList.toggle("collapsed");
  g.appendChild(h);
  const cards = document.createElement("div");
  cards.className = "cards";
  for (const e of entries) {
    cards.appendChild(e.make());
  }
  g.appendChild(cards);
  dash.appendChild(g);
}

function cardShell(title, key) {
  const card = document.createElement("div");
  card.className = "card" + (isPinned(key) ? " pinned" : "");
  const h = document.createElement("h4");
  h.textContent = title;
  h.title = title;
  card.appendChild(h);
  const actions = document.createElement("div");
  actions.className = "card-actions";
  card.appendChild(actions);
  return { card, actions };
}

function actionButton(actions, label, title, onClick, cls) {
  const b = document.createElement("button");
  b.textContent = label;
  b.title = title;
  if (cls) b.className = cls;
  b.onclick = onClick;
  actions.appendChild(b);
  return b;
}

function addPinButton(actions, key) {
  actionButton(actions, "📌", "Pin card", () => togglePin(key), isPinned(key) ? "pin-on" : "");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------- tooltip ----------

function hideTooltip() { $("#tooltip").hidden = true; }

function showTooltip(info) {
  const tip = $("#tooltip");
  if (!info) { tip.hidden = true; return; }
  const rows = info.rows
    .slice()
    .sort((a, b) => (b.point.ys ?? b.point.y) - (a.point.ys ?? a.point.y))
    .map((r) => {
      const v = info.smoothing > 0 ? r.point.ys : r.point.y;
      return `<tr class="${r.closest ? "closest" : ""}">
        <td><span class="swatch" style="background:${r.color}"></span>${escapeHtml(r.name)}</td>
        <td>${fmtVal(v)}</td>
        ${info.smoothing > 0 ? `<td>${fmtVal(r.point.y)}</td>` : ""}
        <td>${r.point.step}</td>
        <td>${fmtWall(r.point.wt)}</td>
      </tr>`;
    })
    .join("");
  const head = `<tr style="color:var(--text-dim)"><td>run</td><td>${info.smoothing > 0 ? "smoothed</td><td>value" : "value"}</td><td>step</td><td>time</td></tr>`;
  const more = info.omitted > 0
    ? `<tr style="color:var(--text-dim)"><td colspan="5">… ${info.omitted} more runs (nearest shown)</td></tr>`
    : "";
  tip.innerHTML = `<table>${head}${rows}${more}</table>`;
  tip.hidden = false;
  const pad = 14;
  let x = info.clientX + pad, y = info.clientY + pad;
  const r = tip.getBoundingClientRect();
  if (x + r.width > innerWidth - 8) x = info.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = info.clientY - r.height - pad;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

// ---------- scalar cards ----------

function makeScalarCard(tag, runs, big) {
  const key = pinKey("scalars", tag);
  const { card, actions } = cardShell(tag, key);
  const canvas = document.createElement("canvas");
  card.appendChild(canvas);
  const meta = document.createElement("div");
  meta.className = "meta";
  card.appendChild(meta);

  let raw = {};           // run -> {points, total}
  let window_ = null;     // [minStep, maxStep] when zoomed

  const chart = new LineChart(canvas, {
    height: big ? 460 : 180,
    onHover: showTooltip,
    onZoom: (lo, hi) => {
      window_ = lo == null ? null : [lo, hi];
      fetchData();
    },
  });

  const maxPoints = big ? 4000 : 800;

  async function fetchData() {
    const rs = runs.filter((r) => state.enabled.has(r));
    if (!rs.length) return;
    // POST: run lists with thousands of entries don't fit in a URL.
    const body = { tag, runs: rs, max_points: maxPoints };
    if (window_) { body.min_step = window_[0]; body.max_step = window_[1]; }
    try {
      const resp = await fetch("/api/scalars", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!resp.ok) return;
      raw = await resp.json();
    } catch (e) { return; }
    draw();
    const totals = Object.values(raw).map((s) => s.total);
    const shown = Object.values(raw).reduce((a, s) => a + s.points.length, 0);
    meta.textContent = `${totals.reduce((a, b) => a + b, 0)} pts (${shown} drawn)` + (window_ ? ` · zoomed [${window_[0]}, ${window_[1]}] — double-click to reset` : "");
  }

  function draw() {
    const list = Object.entries(raw).map(([run, s]) => ({
      name: run,
      color: state.runColor.get(run),
      points: s.points,
      total: s.total,
    }));
    chart.setSeries(list, {
      xType: settings.xType,
      smoothing: settings.smoothing,
      logY: settings.logY,
      startTimes: startTimes(),
    });
  }

  addPinButton(actions, key);
  if (!big) actionButton(actions, "⤢", "Expand", () => openModal(() => makeScalarCard(tag, runs, true)));
  actionButton(actions, "⬇", "Download CSV", () => {
    let csv = "run,wall_time,step,value\n";
    for (const [run, s] of Object.entries(raw)) {
      for (const p of s.points) csv += `${run},${p[0]},${p[1]},${p[2]}\n`;
    }
    downloadFile(`${tag.replace(/[\/\s]/g, "_")}.csv`, csv, "text/csv");
  });

  state.cards.push({ refresh: fetchData, redraw: draw });
  fetchData();
  return card;
}

// ---------- per-run cards (histograms, distributions, images, audio, text) ----------

function makeHistogramCard(tag, run) {
  const key = pinKey("histograms", tag, run);
  const { card, actions } = cardShell(tag, key);
  addRunBadge(card, run);
  const canvas = document.createElement("canvas");
  card.appendChild(canvas);
  const chart = new HistogramChart(canvas, { height: 200 });
  let data = [];
  async function fetchData() {
    try {
      data = await api(`/api/histograms?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}`);
    } catch (e) { return; }
    chart.setData(data, state.runColor.get(run));
  }
  addPinButton(actions, key);
  state.cards.push({ refresh: fetchData, redraw: () => chart.render() });
  fetchData();
  return card;
}

function makeDistributionCard(tag, run) {
  const key = pinKey("distributions", tag, run);
  const { card, actions } = cardShell(tag, key);
  addRunBadge(card, run);
  const canvas = document.createElement("canvas");
  card.appendChild(canvas);
  const chart = new DistributionChart(canvas, { height: 180 });
  async function fetchData() {
    let data;
    try {
      data = await api(`/api/histograms?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}`);
    } catch (e) { return; }
    chart.setData(data, state.runColor.get(run));
  }
  addPinButton(actions, key);
  state.cards.push({ refresh: fetchData, redraw: () => chart.render() });
  fetchData();
  return card;
}

function addRunBadge(card, run) {
  const badge = document.createElement("div");
  badge.className = "meta";
  badge.innerHTML = `<span class="swatch" style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${state.runColor.get(run)}"></span> ${escapeHtml(run)}`;
  card.appendChild(badge);
}

function stepSliderCard(tag, run, kind, renderStep) {
  // Shared scaffold for image/audio/text-like cards with a step slider.
  const key = pinKey(kind, tag, run);
  const { card, actions } = cardShell(tag, key);
  addRunBadge(card, run);
  const holder = document.createElement("div");
  card.appendChild(holder);
  const slider = document.createElement("input");
  slider.type = "range";
  slider.className = "step-slider";
  const meta = document.createElement("div");
  meta.className = "meta";
  card.appendChild(slider);
  card.appendChild(meta);

  let steps = [];
  let atEnd = true;

  function show(i) {
    if (!steps.length) return;
    const s = steps[i];
    meta.textContent = `step ${s.step} · ${fmtWall(s.wall_time)} (${i + 1}/${steps.length})`;
    renderStep(holder, s);
  }
  slider.oninput = () => {
    atEnd = +slider.value === steps.length - 1;
    show(+slider.value);
  };

  async function fetchData() {
    try {
      steps = await api(`/api/${kind}?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}`);
    } catch (e) { return; }
    slider.max = Math.max(steps.length - 1, 0);
    slider.hidden = steps.length < 2;
    if (atEnd) slider.value = steps.length - 1;
    show(+slider.value);
  }

  addPinButton(actions, key);
  state.cards.push({ refresh: fetchData, redraw: () => {} });
  fetchData();
  return card;
}

function makeImageCard(tag, run) {
  return stepSliderCard(tag, run, "images", (holder, s) => {
    holder.className = "img-holder";
    holder.innerHTML = "";
    for (let i = 0; i < s.count; i++) {
      const img = document.createElement("img");
      img.src = `/api/image_data?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}&index=${s.index}&sample=${i}`;
      img.alt = `${tag} step ${s.step}`;
      img.onclick = () => window.open(img.src, "_blank");
      holder.appendChild(img);
    }
  });
}

function makeAudioCard(tag, run) {
  return stepSliderCard(tag, run, "audio", (holder, s) => {
    holder.innerHTML = "";
    for (let i = 0; i < s.count; i++) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = `/api/audio_data?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}&index=${s.index}&sample=${i}`;
      holder.appendChild(audio);
      if (s.labels && s.labels[i]) {
        const l = document.createElement("div");
        l.className = "meta";
        l.textContent = s.labels[i];
        holder.appendChild(l);
      }
    }
  });
}

function makeTextCard(tag, run) {
  const key = pinKey("text", tag, run);
  const { card, actions } = cardShell(tag, key);
  addRunBadge(card, run);
  const holder = document.createElement("div");
  holder.className = "text-steps";
  card.appendChild(holder);
  async function fetchData() {
    let steps;
    try {
      steps = await api(`/api/text?run=${encodeURIComponent(run)}&tag=${encodeURIComponent(tag)}`);
    } catch (e) { return; }
    holder.innerHTML = "";
    for (const s of steps.slice().reverse()) {
      const entry = document.createElement("div");
      entry.className = "text-entry";
      entry.innerHTML = `<div class="step-label">step ${s.step} · ${fmtWall(s.wall_time)}</div>`;
      for (const t of s.texts) {
        const pre = document.createElement("pre");
        pre.textContent = t;
        entry.appendChild(pre);
      }
      holder.appendChild(entry);
    }
  }
  addPinButton(actions, key);
  state.cards.push({ refresh: fetchData, redraw: () => {} });
  fetchData();
  return card;
}

// ---------- hparams ----------

function renderHParams(dash) {
  const runs = Object.keys(state.hparams);
  if (!runs.length) {
    $("#empty-state").hidden = false;
    return;
  }
  const cols = new Set();
  runs.forEach((r) => Object.keys(state.hparams[r]).forEach((k) => cols.add(k)));
  const colList = [...cols].sort();

  const table = document.createElement("table");
  table.className = "hparams-table";
  let sortCol = null, sortDir = 1;

  function render() {
    const rows = runs.slice().sort((a, b) => {
      if (sortCol === null) return a.localeCompare(b);
      const va = state.hparams[a][sortCol], vb = state.hparams[b][sortCol];
      if (va === vb) return 0;
      if (va === undefined) return 1;
      if (vb === undefined) return -1;
      return (va < vb ? -1 : 1) * sortDir;
    });
    let html = "<tr><th data-col=''>run</th>" + colList.map((c) => `<th data-col="${escapeHtml(c)}">${escapeHtml(c)}</th>`).join("") + "</tr>";
    for (const r of rows) {
      html += `<tr><td><span class="swatch" style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${state.runColor.get(r)}"></span> ${escapeHtml(r)}</td>`;
      html += colList.map((c) => {
        const v = state.hparams[r][c];
        return `<td>${v === undefined ? "" : escapeHtml(typeof v === "number" ? fmtVal(v) : String(v))}</td>`;
      }).join("");
      html += "</tr>";
    }
    table.innerHTML = html;
    table.querySelectorAll("th").forEach((th) => {
      th.onclick = () => {
        const c = th.dataset.col || null;
        if (sortCol === c) sortDir = -sortDir;
        else { sortCol = c; sortDir = 1; }
        render();
      };
    });
  }
  render();
  dash.appendChild(table);
}

// ---------- modal ----------

function openModal(makeContent) {
  const modal = $("#modal");
  const body = $("#modal-body");
  body.innerHTML = "";
  body.appendChild(makeContent());
  modal.hidden = false;
}
$("#modal").addEventListener("click", (e) => {
  if (e.target.id === "modal") { $("#modal").hidden = true; hideTooltip(); }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { $("#modal").hidden = true; hideTooltip(); }
});

// ---------- misc ----------

function downloadFile(name, content, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

// ---------- settings wiring ----------

function applyTheme() {
  document.body.dataset.theme = settings.theme;
  state.cards.forEach((c) => c.redraw());
}

function wireControls() {
  const smooth = $("#smoothing");
  smooth.value = settings.smoothing;
  $("#smoothing-val").textContent = settings.smoothing;
  smooth.oninput = debounce(() => {
    settings.smoothing = +smooth.value;
    $("#smoothing-val").textContent = smooth.value;
    saveSettings();
    state.cards.forEach((c) => c.redraw());
  }, 60);

  document.querySelectorAll("#xtype-group button").forEach((b) => {
    b.classList.toggle("active", b.dataset.xtype === settings.xType);
    b.onclick = () => {
      settings.xType = b.dataset.xtype;
      document.querySelectorAll("#xtype-group button").forEach((x) => x.classList.toggle("active", x === b));
      saveSettings();
      state.cards.forEach((c) => c.redraw());
    };
  });

  const logY = $("#log-y");
  logY.checked = settings.logY;
  logY.onchange = () => {
    settings.logY = logY.checked;
    saveSettings();
    state.cards.forEach((c) => c.redraw());
  };

  const tagFilter = $("#tag-filter");
  tagFilter.value = settings.tagRegex;
  tagFilter.oninput = debounce(() => {
    settings.tagRegex = tagFilter.value;
    saveSettings();
    rebuildDashboard();
  }, 250);

  const runFilter = $("#run-filter");
  runFilter.value = settings.runRegex;
  runFilter.oninput = debounce(() => {
    settings.runRegex = runFilter.value;
    saveSettings();
    renderRunList();
  }, 250);

  $("#runs-all").onclick = () => {
    visibleRuns().forEach((n) => state.enabled.add(n));
    saveSettings();
    renderRunList();
    rebuildDashboard();
  };
  $("#runs-none").onclick = () => {
    visibleRuns().forEach((n) => state.enabled.delete(n));
    saveSettings();
    renderRunList();
    rebuildDashboard();
  };

  $("#refresh-btn").onclick = () => fullRefresh(true);

  const auto = $("#auto-reload");
  auto.checked = settings.autoReload;
  auto.onchange = () => {
    settings.autoReload = auto.checked;
    saveSettings();
  };

  $("#theme-btn").onclick = () => {
    settings.theme = settings.theme === "dark" ? "light" : "dark";
    saveSettings();
    applyTheme();
  };

  window.addEventListener("resize", debounce(() => state.cards.forEach((c) => c.redraw()), 150));
}

// ---------- refresh loop ----------

async function fullRefresh(rebuild) {
  const prevTags = JSON.stringify(state.tags);
  const prevRuns = JSON.stringify(state.runs.map((r) => r.name));
  await loadMeta();
  renderTabs();
  renderRunList();
  const structureChanged =
    prevTags !== JSON.stringify(state.tags) ||
    prevRuns !== JSON.stringify(state.runs.map((r) => r.name));
  if (rebuild || structureChanged) rebuildDashboard();
  else state.cards.forEach((c) => c.refresh());
}

async function pollLoop() {
  for (;;) {
    await new Promise((res) => setTimeout(res, 30_000));
    if (!settings.autoReload) continue;
    try {
      const { generation } = await api("/api/data_status");
      if (generation !== state.generation) {
        state.generation = generation;
        await fullRefresh(false);
      }
    } catch (e) { /* server briefly unavailable */ }
  }
}

// ---------- boot ----------

(async function boot() {
  applyTheme();
  try {
    const { generation } = await api("/api/data_status");
    state.generation = generation;
  } catch (e) {}
  await loadMeta();
  wireControls();
  renderTabs();
  renderRunList();
  rebuildDashboard();
  pollLoop();
})();
