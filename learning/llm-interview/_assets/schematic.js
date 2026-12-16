(() => {
  "use strict";
  const ns = "http://www.w3.org/2000/svg";

  const svgPresentation = {
    "sg-node-shape": {fill: "#ffffff", stroke: "#68828e", "stroke-width": 1.5},
    "sg-store-top": {fill: "none", stroke: "#68828e", "stroke-width": 1.3},
    "sg-region": {fill: "#f2f6f8", "fill-opacity": .75, stroke: "#d0dfe5", "stroke-width": 1.4, "stroke-dasharray": "7 5"},
    "sg-region-label": {fill: "#536976", "font-size": 14, "font-weight": 650},
    "sg-label": {fill: "#12212b", "font-size": 16, "font-weight": 650},
    "sg-sub": {fill: "#536976", "font-size": 13},
    "sg-edge": {fill: "none", stroke: "#58727f", "stroke-width": 1.7},
    "sg-edge-gradient": {stroke: "#996403", "stroke-dasharray": "7 4"},
    "sg-edge-control": {stroke: "#536976", "stroke-dasharray": "5 4"},
    "sg-edge-residual": {stroke: "#0b7780"},
    "sg-edge-return": {stroke: "#0b7780", "stroke-dasharray": "6 4"},
    "sg-arrow": {fill: "#58727f"},
    "sg-arrow-gradient": {fill: "#996403"},
    "sg-arrow-residual": {fill: "#0b7780"},
    "sg-arrow-return": {fill: "#0b7780"},
    "sg-edge-label": {fill: "#12212b", stroke: "#ffffff", "stroke-width": 5, "paint-order": "stroke", "stroke-linejoin": "round", "font-size": 12},
    "sg-matrix-value": {fill: "#12212b", "font-size": 11, "font-family": "ui-monospace, monospace"},
    "matrix-positive": {fill: "#0b7780"},
    "matrix-negative": {fill: "#996403"},
    "sg-note": {fill: "#536976", "font-size": 13}
  };

  function svgElement(tag, attributes = {}, text) {
    const node = document.createElementNS(ns, tag);
    const presentation = Object.assign({}, ...String(attributes.class || "").split(/\s+/).map((name) => svgPresentation[name]));
    for (const [key, value] of Object.entries({...presentation, ...attributes})) node.setAttribute(key, String(value));
    if (text !== undefined) node.textContent = String(text);
    return node;
  }

  function lines(value) {
    if (value === undefined || value === null) return [];
    return Array.isArray(value) ? value.map(String) : [String(value)];
  }

  function port(node, side, offset = .5) {
    if (side === "left") return [node.x, node.y + node.h * offset];
    if (side === "right") return [node.x + node.w, node.y + node.h * offset];
    if (side === "top") return [node.x + node.w * offset, node.y];
    return [node.x + node.w * offset, node.y + node.h];
  }

  function route(edge, byId) {
    const fromSide = edge.fromPort || "bottom";
    const toSide = edge.toPort || "top";
    const start = port(byId.get(edge.from), fromSide, edge.fromOffset);
    const end = port(byId.get(edge.to), toSide, edge.toOffset);
    let intermediate = edge.points;
    if (!intermediate) {
      const verticalFrom = fromSide === "top" || fromSide === "bottom";
      const verticalTo = toSide === "top" || toSide === "bottom";
      if (start[0] === end[0] || start[1] === end[1]) intermediate = [];
      else if (verticalFrom && verticalTo) {
        const middle = (start[1] + end[1]) / 2;
        intermediate = [[start[0], middle], [end[0], middle]];
      } else if (!verticalFrom && !verticalTo) {
        const middle = (start[0] + end[0]) / 2;
        intermediate = [[middle, start[1]], [middle, end[1]]];
      } else if (verticalFrom) intermediate = [[start[0], end[1]]];
      else intermediate = [[end[0], start[1]]];
    }
    return [start, ...intermediate, end].filter((point, index, points) => index === 0 || point[0] !== points[index - 1][0] || point[1] !== points[index - 1][1]);
  }

  function roundedPath(points) {
    let path = "M " + points[0].join(" ");
    for (let index = 1; index < points.length - 1; index++) {
      const [x, y] = points[index];
      const before = points[index - 1];
      const after = points[index + 1];
      const firstLength = Math.hypot(x - before[0], y - before[1]);
      const nextLength = Math.hypot(after[0] - x, after[1] - y);
      const radius = Math.min(7, firstLength / 2, nextLength / 2);
      const entry = [x - (x - before[0]) / firstLength * radius, y - (y - before[1]) / firstLength * radius];
      const exit = [x + (after[0] - x) / nextLength * radius, y + (after[1] - y) / nextLength * radius];
      path += " L " + entry.join(" ") + " Q " + x + " " + y + " " + exit.join(" ");
    }
    return path + " L " + points.at(-1).join(" ");
  }

  function labelPosition(points) {
    let best = [points[0], points.at(-1)];
    let longest = 0;
    for (let index = 1; index < points.length; index++) {
      const first = points[index - 1];
      const last = points[index];
      const length = Math.hypot(first[0] - last[0], first[1] - last[1]);
      if (length > longest) { longest = length; best = [first, last]; }
    }
    return [(best[0][0] + best[1][0]) / 2, (best[0][1] + best[1][1]) / 2 - 7];
  }

  function matrix(node, group) {
    const values = node.values;
    const columns = values[0].length;
    const rows = values.length;
    const labelHeight = 30 + 18 * lines(node.sub).length;
    const top = node.y + labelHeight;
    const cellWidth = (node.w - 20) / columns;
    const cellHeight = (node.h - labelHeight - 10) / rows;
    const magnitude = Math.max(1, ...values.flat().filter((value) => typeof value === "number").map(Math.abs));
    values.forEach((row, i) => row.forEach((value, j) => {
      const numeric = typeof value === "number";
      const strength = numeric ? Math.min(1, Math.abs(value) / magnitude) : 0;
      const cell = svgElement("rect", {
        x: node.x + 10 + j * cellWidth + 1,
        y: top + i * cellHeight + 1,
        width: cellWidth - 3,
        height: cellHeight - 3,
        rx: 3,
        class: numeric && value < 0 ? "matrix-negative" : "matrix-positive",
        "fill-opacity": .07 + strength * .55
      });
      group.append(cell);
      group.append(svgElement("text", {
        x: node.x + 10 + (j + .5) * cellWidth,
        y: top + (i + .5) * cellHeight + 4,
        class: "sg-matrix-value", "text-anchor": "middle"
      }, value));
    }));
  }

  function drawNode(node) {
    const group = svgElement("g", {
      class: "sg-node sg-" + (node.kind || "op") + " tone-" + (node.tone || "plain"),
      "data-node-id": node.id, tabindex: "0", role: "button",
      "aria-label": [...lines(node.label), ...lines(node.sub)].join("，"),
      "aria-pressed": "false"
    });
    group.append(svgElement("title", {}, node.detail));
    if (node.kind === "store") {
      const r = Math.min(10, node.h / 8);
      const path = `M ${node.x} ${node.y + r} C ${node.x} ${node.y - r / 3} ${node.x + node.w} ${node.y - r / 3} ${node.x + node.w} ${node.y + r} V ${node.y + node.h - r} C ${node.x + node.w} ${node.y + node.h + r / 3} ${node.x} ${node.y + node.h + r / 3} ${node.x} ${node.y + node.h - r} Z`;
      group.append(svgElement("path", {d: path, class: "sg-node-shape"}));
      group.append(svgElement("path", {d: `M ${node.x} ${node.y + r} C ${node.x} ${node.y + 2.3 * r} ${node.x + node.w} ${node.y + 2.3 * r} ${node.x + node.w} ${node.y + r}`, class: "sg-store-top"}));
    } else if (node.kind === "decision") {
      group.append(svgElement("path", {d: `M ${node.x + node.w / 2} ${node.y} L ${node.x + node.w} ${node.y + node.h / 2} L ${node.x + node.w / 2} ${node.y + node.h} L ${node.x} ${node.y + node.h / 2} Z`, class: "sg-node-shape"}));
    } else if (node.kind !== "label") {
      group.append(svgElement("rect", {x: node.x, y: node.y, width: node.w, height: node.h, rx: node.kind === "param" ? 18 : 6, class: "sg-node-shape"}));
    }
    const label = lines(node.label);
    const sub = lines(node.sub);
    const lineHeight = 21;
    const center = node.x + node.w / 2;
    const firstY = node.kind === "matrix" ? node.y + 23 : node.y + node.h / 2 - (label.length + sub.length - 1) * lineHeight / 2 + 5 + (node.kind === "store" ? 5 : 0);
    label.forEach((text, index) => group.append(svgElement("text", {x: center, y: firstY + index * lineHeight, class: "sg-label", "text-anchor": "middle"}, text)));
    sub.forEach((text, index) => group.append(svgElement("text", {x: center, y: firstY + (label.length + index) * lineHeight, class: "sg-sub", "text-anchor": "middle"}, text)));
    if (node.kind === "matrix" && node.values) matrix(node, group);
    return group;
  }

  for (const figure of document.querySelectorAll("[data-schematic]")) {
    const graph = JSON.parse(figure.querySelector("[data-graph]").textContent);
    const byId = new Map(graph.nodes.map((node) => [node.id, node]));
    const viewport = figure.querySelector(".schematic-scroll");
    const markerPrefix = figure.dataset.lessonId + "-arrow-";
    const svg = svgElement("svg", {viewBox: `0 0 ${graph.width} ${graph.height}`, class: "mechanism-svg", "font-family": 'system-ui, "PingFang SC", sans-serif', role: "group", "aria-label": graph.title, "aria-describedby": figure.querySelector("figcaption p").id, xmlns: ns});
    svg.style.display = "block";
    svg.style.height = "auto";
    svg.style.maxWidth = "none";
    const defs = svgElement("defs");
    for (const kind of ["data", "gradient", "control", "residual", "return"]) {
      const marker = svgElement("marker", {id: markerPrefix + kind, markerWidth: 9, markerHeight: 7, refX: 8, refY: 3.5, orient: "auto", markerUnits: "userSpaceOnUse"});
      marker.append(svgElement("path", {d: "M 0 0 L 8 3.5 L 0 7 Z", class: "sg-arrow sg-arrow-" + kind}));
      defs.append(marker);
    }
    svg.append(defs);
    for (const group of graph.groups || []) {
      svg.append(svgElement("rect", {x: group.x, y: group.y, width: group.w, height: group.h, rx: 12, class: "sg-region"}));
      svg.append(svgElement("text", {x: group.x + 13, y: group.y + 23, class: "sg-region-label"}, group.label));
    }
    const edges = [];
    for (const edge of graph.edges) {
      const kind = edge.kind || "data";
      const points = route(edge, byId);
      const group = svgElement("g", {class: "sg-connection", "data-from": edge.from, "data-to": edge.to});
      group.append(svgElement("path", {d: roundedPath(points), class: "sg-edge sg-edge-" + kind, "marker-end": `url(#${markerPrefix}${kind})`}));
      if (edge.label) {
        const [x, y] = labelPosition(points);
        group.append(svgElement("text", {x: edge.labelX ?? x, y: edge.labelY ?? y, "text-anchor": "middle", class: "sg-edge-label"}, edge.label));
      }
      edges.push({data: edge, node: group});
      svg.append(group);
    }
    const nodes = new Map();
    for (const node of graph.nodes) {
      const group = drawNode(node);
      svg.append(group);
      nodes.set(node.id, group);
    }
    for (const note of graph.notes || []) svg.append(svgElement("text", {x: note.x, y: note.y, class: "sg-note"}, note.text));
    viewport.append(svg);
    figure.dataset.diagramReady = "true";

    let current = -1;
    const liveDetails = new Map();
    const title = figure.querySelector("[data-node-title]");
    const detail = figure.querySelector("[data-node-detail]");
    const previous = figure.querySelector("[data-graph-prev]");
    const next = figure.querySelector("[data-graph-next]");
    const position = figure.querySelector("[data-graph-position]");
    const zoom = figure.querySelector("[data-zoom]");
    const zoomOutput = figure.querySelector("[data-zoom-output]");

    function select(index) {
      current = index;
      const active = graph.nodes[index];
      for (const [id, node] of nodes) {
        node.classList.toggle("selected", id === active.id);
        node.setAttribute("aria-pressed", String(id === active.id));
      }
      edges.forEach(({data, node}) => node.classList.toggle("selected", data.from === active.id || data.to === active.id));
      title.textContent = [...lines(active.label), ...lines(active.sub)].join(" · ");
      detail.textContent = active.detail + (liveDetails.has(active.id) ? " 当前演示值为 " + liveDetails.get(active.id) + "。" : "");
      position.textContent = (index + 1) + " / " + graph.nodes.length;
      previous.disabled = index === 0;
      next.disabled = index === graph.nodes.length - 1;
    }
    document.addEventListener("state-matrix-update", (event) => {
      const {count, parameters, result} = event.detail;
      const lesson = figure.dataset.lessonId;
      const isDelta = lesson === "gated-delta-net" && parameters.rule !== "linear";
      const isLinear = lesson === "linear-attention" && parameters.rule === "linear";
      const values = new Map();
      const vector = (numbers) => numbers.map((value) => value.toFixed(2)).join(" ");
      if (count > 0 && (isDelta || isLinear)) {
        values.set("k", vector(result.key));
        values.set("v", vector(result.target));
        values.set("q", vector(result.key));
        values.set("out", vector(result.output));
        if (isDelta) {
          values.set("alpha", "α = " + (parameters.rule === "gated-delta" ? parameters.alpha : 1).toFixed(2));
          values.set("beta", "β = " + parameters.beta.toFixed(2));
          values.set("pred", vector(result.prediction));
          values.set("res", vector(result.residual));
          values.set("sp", "4 × 4 · t = " + (count - 1));
          values.set("add", "4 × 4 · t = " + count);
        }
      }
      liveDetails.clear();
      graph.nodes.forEach((node) => {
        const displayed = nodes.get(node.id).querySelectorAll(".sg-sub");
        const original = lines(node.sub);
        displayed.forEach((text, index) => { text.textContent = index === 0 && values.has(node.id) ? values.get(node.id) : original[index]; });
        if (values.has(node.id)) liveDetails.set(node.id, values.get(node.id));
      });
      if (current >= 0) select(current);
    });
    graph.nodes.forEach((node, index) => {
      const element = nodes.get(node.id);
      element.addEventListener("click", () => select(index));
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(index); }
      });
    });
    previous.addEventListener("click", () => select(current - 1));
    next.addEventListener("click", () => select(current + 1));
    function resize() {
      const percent = Number(zoom.value);
      const fitWidth = Math.max(760, viewport.clientWidth - 4);
      svg.style.width = fitWidth * percent / 100 + "px";
      zoomOutput.value = percent + "%";
    }
    zoom.addEventListener("input", resize);
    figure.querySelector("[data-fit]").addEventListener("click", () => { zoom.value = "100"; resize(); viewport.scrollTo(0, 0); });
    const fullscreen = figure.querySelector("[data-fullscreen]");
    let placeholder = null;
    function setExpanded(expanded) {
      if (expanded) {
        placeholder = document.createElement("div");
        placeholder.style.height = figure.getBoundingClientRect().height + "px";
        placeholder.setAttribute("aria-hidden", "true");
        figure.before(placeholder);
        figure.setAttribute("role", "dialog");
        figure.setAttribute("aria-modal", "true");
        figure.setAttribute("aria-label", graph.title);
      } else {
        placeholder?.remove();
        placeholder = null;
        figure.removeAttribute("role");
        figure.removeAttribute("aria-modal");
        figure.removeAttribute("aria-label");
      }
      figure.classList.toggle("is-expanded", expanded);
      document.body.classList.toggle("diagram-expanded", expanded);
      fullscreen.textContent = expanded ? "收起大图 · Esc" : "全屏看图";
      fullscreen.setAttribute("aria-expanded", String(expanded));
      resize();
      fullscreen.focus({preventScroll: true});
    }
    fullscreen.setAttribute("aria-expanded", "false");
    fullscreen.addEventListener("click", () => setExpanded(!figure.classList.contains("is-expanded")));
    document.addEventListener("keydown", (event) => {
      if (!figure.classList.contains("is-expanded")) return;
      if (event.key === "Escape") { event.preventDefault(); setExpanded(false); }
      if (event.key === "Tab") {
        const focusable = [...figure.querySelectorAll('button:not(:disabled), input, [tabindex="0"]')];
        const first = focusable[0];
        const last = focusable.at(-1);
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      }
    });
    new ResizeObserver(resize).observe(viewport);
    figure.querySelector(".schematic-tools").hidden = false;
    select(0);
    resize();
  }
})();
