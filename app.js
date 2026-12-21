// Trace Atlas v0 spike.
// Python (trace_atlas/) is the tested reference for the Schur trace;
// the small linear algebra below mirrors it for live window toggling
// in the browser. If the two ever disagree, the Python tests win.

const COMMUNITY_COLORS = ["#2563eb", "#d97706", "#059669", "#7c3a2d", "#7c3aed"];
const CURRENT_COLOR = "#dc2626";
const TRAIL_COLOR = "#ea7a1e";
const EDGE_THRESHOLD = 0.015;
const TRAIL_LENGTH = 14;
const DEFAULT_VISIBLE = {
  "paper-rgb": [0, 1],
  "synthetic-12": [0, 4, 8],
};

// ---------- small matrix helpers ----------
function invert(matrix) {
  const n = matrix.length;
  const aug = matrix.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) pivot = r;
    }
    if (Math.abs(aug[pivot][col]) < 1e-12) {
      throw new Error("hidden block (I - c) is singular");
    }
    [aug[col], aug[pivot]] = [aug[pivot], aug[col]];
    const div = aug[col][col];
    aug[col] = aug[col].map((v) => v / div);
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor !== 0) {
        aug[r] = aug[r].map((v, j) => v - factor * aug[col][j]);
      }
    }
  }
  return aug.map((row) => row.slice(n));
}

function block(kernel, rows, cols) {
  return rows.map((r) => cols.map((c) => kernel[r][c]));
}

function matMul(a, b) {
  return a.map((row) =>
    b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));
}

function schurTrace(kernel, visible) {
  const n = kernel.length;
  const hidden = Array.from({ length: n }, (_, i) => i)
    .filter((i) => !visible.includes(i));
  const a = block(kernel, visible, visible);
  if (hidden.length === 0) return a;
  const b = block(kernel, visible, hidden);
  const c = block(kernel, hidden, hidden);
  const d = block(kernel, hidden, visible);
  const iMinusC = c.map((row, i) =>
    row.map((v, j) => (i === j ? 1 : 0) - v));
  const excursionTerm = matMul(b, matMul(invert(iMinusC), d));
  return a.map((row, i) => row.map((v, j) => v + excursionTerm[i][j]));
}

function sampledFromWindowCounts(counts) {
  // Real-data datasets: counts already pooled per window by
  // delete-hidden-then-count over every cell (see generate_v1.py).
  // Row-normalise only — never re-derive them from lag-1 counts.
  const probs = counts.map((row) => {
    const total = row.reduce((s, v) => s + v, 0);
    return total === 0 ? row.map(() => null) : row.map((v) => v / total);
  });
  const visibleSteps = counts.reduce(
    (sum, row) => sum + row.reduce((s, v) => s + v, 0), 0);
  return { probs, counts, visibleSteps };
}

function sampledTrace(run, visible) {
  const index = new Map(visible.map((s, i) => [s, i]));
  const sub = run.filter((s) => index.has(s));
  const k = visible.length;
  const counts = Array.from({ length: k }, () => Array(k).fill(0));
  for (let t = 0; t + 1 < sub.length; t++) {
    counts[index.get(sub[t])][index.get(sub[t + 1])] += 1;
  }
  const probs = counts.map((row) => {
    const total = row.reduce((s, v) => s + v, 0);
    return total === 0 ? row.map(() => null) : row.map((v) => v / total);
  });
  return { probs, counts, visibleSteps: sub.length };
}

// ---------- DOM refs ----------
const $ = (id) => document.getElementById(id);
const datasetSelect = $("dataset-select");
const descriptionEl = $("dataset-description");
const windowControlsEl = $("window-controls");
const graphEl = $("graph");
const graphSummaryEl = $("graph-summary");
const nodeInfoEl = $("node-info");
const legendEl = $("community-legend");
const playButton = $("play-button");
const restartButton = $("restart-button");
const stepSlider = $("step-slider");
const stepInfoEl = $("step-info");
const diffSummaryEl = $("diff-summary");

const GRAPH_SUMMARY_BASE = graphSummaryEl.textContent;
let datasets = [];
let dataset = null;
let visible = [];
let step = 0;
let playing = false;
let playTimer = null;
let renderer = null;
let graph = null;
let SigmaCtor = null;
let GraphCtor = null;

// ---------- graph ----------
function communityColor(community) {
  return COMMUNITY_COLORS[((community % COMMUNITY_COLORS.length) + COMMUNITY_COLORS.length) % COMMUNITY_COLORS.length];
}

function trailEdges() {
  const trail = new Map();
  const run = dataset.run;
  const from = Math.max(0, step - TRAIL_LENGTH);
  for (let t = from; t < step && t + 1 < run.length; t++) {
    trail.set(`${run[t]}->${run[t + 1]}`, t);
  }
  return trail;
}

function buildGraph() {
  if (!SigmaCtor || !GraphCtor) return;
  if (renderer) { renderer.kill(); renderer = null; }
  graphEl.textContent = "";
  graph = new GraphCtor({ type: "directed", multi: true, allowSelfLoops: true });

  dataset.states.forEach((state, i) => {
    graph.addNode(String(state.id), {
      // JSON positions are in [0,1]; Sigma node sizes are in graph
      // units, so scale positions to a ~200-unit field.
      x: state.x * 200 - 100, y: state.y * 200 - 100,
      label: state.label,
      color: communityColor(state.community),
      size: 5 + Math.sqrt(dataset.stationary[i]) * 15,
    });
  });

  let hiddenEdges = 0;
  dataset.kernel.forEach((row, i) => {
    row.forEach((p, j) => {
      if (p < EDGE_THRESHOLD) { hiddenEdges += 1; return; }
      graph.addEdge(String(i), String(j), {
        size: 0.6 + p * 5,
        color: "rgba(90,110,140,0.55)",
      });
    });
  });

  graphSummaryEl.textContent = hiddenEdges > 0
    ? `${GRAPH_SUMMARY_BASE} ${hiddenEdges} edges below ${EDGE_THRESHOLD} are hidden.`
    : GRAPH_SUMMARY_BASE;

  renderer = new SigmaCtor(graph, graphEl, {
    defaultEdgeType: "arrow",
    nodeReducer: (node, attrs) => {
      const id = Number(node);
      let { color, size, label } = attrs;
      if (!visible.includes(id)) { color = "#cbd5e1"; label = ""; }
      if (id === dataset.run[step]) { color = CURRENT_COLOR; size += 3; label = attrs.label; }
      return { ...attrs, color, size, label };
    },
    edgeReducer: (edge, attrs) => {
      const src = graph.source(edge);
      const dst = graph.target(edge);
      const trail = trailEdges();
      const key = `${src}->${dst}`;
      if (trail.has(key)) {
        const age = step - 1 - trail.get(key);
        const alpha = Math.max(0.25, 1 - age / TRAIL_LENGTH);
        return { ...attrs, color: TRAIL_COLOR, size: attrs.size + 1.5,
                 alpha };
      }
      return attrs;
    },
  });

  fitCamera(renderer, graph);

  renderer.on("enterNode", ({ node }) => {
    const id = Number(node);
    const state = dataset.states[id];
    const seen = visible.includes(id) ? "visible" : "hidden from observer window";
    nodeInfoEl.textContent =
      `${state.label} — stationary probability ` +
      `${(dataset.stationary[id] * 100).toFixed(1)}%, ` +
      `community ${state.community + 1}, ${seen}.`;
  });
  renderer.on("leaveNode", () => {
    nodeInfoEl.textContent = "Hover or tap a node for details.";
  });
  renderer.refresh?.();
}

function fitCamera(rendererInstance, graphInstance) {
  // Sigma fits by height at ratio 1; in a portrait container the graph
  // then clips horizontally. Zoom out by the aspect factor instead.
  const xs = [];
  const ys = [];
  graphInstance.forEachNode((node, attrs) => { xs.push(attrs.x); ys.push(attrs.y); });
  const extentW = Math.max(...xs) - Math.min(...xs);
  const extentH = Math.max(...ys) - Math.min(...ys);
  const extentMax = Math.max(extentW, extentH) || 1;
  const aspect = graphEl.clientHeight / Math.max(1, graphEl.clientWidth);
  const ratio = Math.min(2.2, Math.max(1.05, aspect * (extentW / extentMax) * 1.05));
  rendererInstance.getCamera().setState({ x: 0.5, y: 0.5, ratio });
}

function refreshGraph() {
  renderer?.refresh?.();
}

// ---------- matrices ----------
function el(tag, text, scope) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (scope) node.scope = scope;
  return node;
}

function buildTable(tableEl, values, labels, caption) {
  tableEl.textContent = "";
  tableEl.appendChild(el("caption", caption));
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  headRow.appendChild(el("th", ""));
  labels.forEach((label) => headRow.appendChild(el("th", label, "col")));
  thead.appendChild(headRow);
  tableEl.appendChild(thead);

  const tbody = document.createElement("tbody");
  values.forEach((row, i) => {
    const tr = document.createElement("tr");
    tr.appendChild(el("th", labels[i], "row"));
    row.forEach((v) => {
      const td = document.createElement("td");
      if (v === null || Number.isNaN(v)) {
        td.textContent = "—";
      } else {
        td.textContent = v.toFixed(3);
        td.style.backgroundColor = `rgba(30,100,220,${(0.06 + 0.8 * v).toFixed(3)})`;
        if (v > 0.55) td.classList.add("hot");
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  tableEl.appendChild(tbody);
}

function renderMatrices() {
  const labels = visible.map((i) => dataset.states[i].label);
  const raw = block(dataset.kernel, visible, visible);
  let schur;
  try {
    schur = schurTrace(dataset.kernel, visible);
  } catch (err) {
    schur = visible.map(() => visible.map(() => null));
    diffSummaryEl.textContent = `Schur trace unavailable: ${err.message}`;
  }
  const windowCounts = dataset.sampledWindows?.[visible.join(",")];
  const sampled = windowCounts
    ? sampledFromWindowCounts(windowCounts)
    : sampledTrace(dataset.run, visible);

  buildTable($("matrix-raw"), raw, labels,
    "Raw visible×visible block a (rows may sum to less than 1)");
  buildTable($("matrix-schur"), schur, labels,
    "Schur trace p_A = a + b(I−c)^{-1}d");
  buildTable($("matrix-sampled"), sampled.probs, labels,
    dataset.sampledWindows
      ? `Sampled trace — pooled over all cells (${sampled.visibleSteps} visible transitions)`
      : `Sampled trace — ${sampled.visibleSteps} visible steps in run`);

  if (!diffSummaryEl.textContent.startsWith("Schur trace unavailable")) {
    let maxDiff = 0;
    let compared = 0;
    schur.forEach((row, i) => row.forEach((v, j) => {
      const s = sampled.probs[i][j];
      if (v !== null && s !== null) {
        maxDiff = Math.max(maxDiff, Math.abs(v - s));
        compared += 1;
      }
    }));
    diffSummaryEl.textContent =
      `Largest |Schur − sampled| entry: ${maxDiff.toFixed(3)}` +
      (compared ? "" : " (no comparable entries)") +
      `. With the full window selected, all three matrices coincide.`;
  }
}

// ---------- walk playback ----------
function renderStep() {
  const current = dataset.run[step];
  const state = dataset.states[current];
  stepSlider.value = String(step);
  const hiddenNote = visible.includes(current)
    ? "visible to the observer window"
    : "hidden from the observer window — part of an excursion";
  stepInfoEl.textContent =
    `Step ${step + 1} of ${dataset.run.length}: at ${state.label} ` +
    `(community ${state.community + 1}, ${hiddenNote}).`;
  refreshGraph();
}

function setPlaying(next) {
  playing = next;
  playButton.textContent = playing ? "Pause" : "Play";
  if (playing) {
    playTimer = setInterval(() => {
      if (step >= dataset.run.length - 1) { setPlaying(false); return; }
      step += 1;
      renderStep();
    }, 130);
  } else {
    clearInterval(playTimer);
  }
}

playButton.addEventListener("click", () => {
  if (!playing && step >= dataset.run.length - 1) {
    step = 0;
    renderStep();
  }
  setPlaying(!playing);
});
restartButton.addEventListener("click", () => {
  setPlaying(false);
  step = 0;
  renderStep();
});
stepSlider.addEventListener("input", () => {
  setPlaying(false);
  step = Number(stepSlider.value);
  renderStep();
});

// ---------- observer window controls ----------
function renderWindowControls() {
  windowControlsEl.textContent = "";
  dataset.states.forEach((state) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.id = `visible-${state.id}`;
    box.dataset.stateId = String(state.id);
    box.checked = visible.includes(state.id);
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = communityColor(state.community);
    swatch.setAttribute("aria-hidden", "true");
    label.append(box, swatch, document.createTextNode(state.label));
    windowControlsEl.appendChild(label);

    box.addEventListener("change", () => {
      const id = Number(box.dataset.stateId);
      let next = box.checked
        ? [...visible, id].sort((a, b) => a - b)
        : visible.filter((v) => v !== id);
      if (next.length === 0) {
        box.checked = true; // an observer must attend to at least one state
        next = visible;
      }
      visible = next;
      diffSummaryEl.textContent = "";
      renderMatrices();
      renderStep();
    });
  });
}

function renderLegend() {
  legendEl.textContent = "";
  const communities = [...new Set(dataset.states.map((s) => s.community))]
    .sort((a, b) => a - b);
  communities.forEach((community) => {
    const li = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = communityColor(community);
    swatch.setAttribute("aria-hidden", "true");
    const name = communities.length === 1
      ? "single community"
      : `Community ${community + 1}`;
    li.append(swatch, document.createTextNode(name));
    legendEl.appendChild(li);
  });
}

// ---------- dataset ----------
function loadDataset(id) {
  setPlaying(false);
  dataset = datasets.find((d) => d.id === id) ?? datasets[0];
  descriptionEl.textContent = dataset.description;
  visible = (DEFAULT_VISIBLE[dataset.id]
    ?? (dataset.id.startsWith("xenobot-")
      ? [0, 1]
      : dataset.states.map((s) => s.id)))
    .slice();
  step = 0;
  stepSlider.max = String(dataset.run.length - 1);
  stepSlider.value = "0";
  renderWindowControls();
  renderLegend();
  buildGraph();
  renderMatrices();
  renderStep();
}

datasetSelect.addEventListener("change", () => loadDataset(datasetSelect.value));

// ---------- init ----------
async function init() {
  try {
    const response = await fetch("data/v0.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    datasets = payload.datasets;
    try {
      const v1Response = await fetch("data/v1.json");
      if (v1Response.ok) {
        const v1Payload = await v1Response.json();
        datasets = [...datasets, ...v1Payload.datasets];
      }
    } catch (v1Err) {
      console.warn("v1 data unavailable, synthetic only:", v1Err);
    }
  } catch (err) {
    graphEl.textContent =
      "Could not load data/v0.json. Serve the folder over HTTP " +
      "(python -m http.server) — file:// fetch is blocked by the browser.";
    console.error(err);
    return;
  }

  const groups = [
    ["Synthetic kernels (v0)", datasets.filter((d) => !d.source)],
    ["Xenobot calcium — real data (v1)", datasets.filter((d) => d.source)],
  ];
  groups.forEach(([groupLabel, groupDatasets]) => {
    if (groupDatasets.length === 0) return;
    const optgroup = document.createElement("optgroup");
    optgroup.label = groupLabel;
    groupDatasets.forEach((d) => {
      const option = document.createElement("option");
      option.value = d.id;
      option.textContent = d.label;
      optgroup.appendChild(option);
    });
    datasetSelect.appendChild(optgroup);
  });

  try {
    const [sigmaModule, graphologyModule] = await Promise.all([
      import("sigma"),
      import("graphology"),
    ]);
    SigmaCtor = sigmaModule.default;
    GraphCtor = graphologyModule.default;
  } catch (err) {
    graphEl.textContent =
      "Graph library (Sigma.js) failed to load from CDN — needs internet. " +
      "The tables and playback below still work.";
    console.error(err);
  }

  loadDataset(datasets[0].id);
}

init();
