(() => {
  "use strict";
  const sequence = ["A", "B", "A", "C", "B", "A", "C", "B"];
  const targets = [
    [.9, -.2, .3, .6], [-.4, .8, .5, -.1], [-.7, .4, .2, .9], [.1, -.8, .7, .2],
    [.8, .2, -.4, .6], [.2, .9, -.6, .1], [-.5, .3, .8, -.7], [.1, -.5, .9, .3]
  ];
  const zero = () => Array.from({length: 4}, () => Array(4).fill(0));
  const dot = (a, b) => a.reduce((total, value, index) => total + value * b[index], 0);
  const read = (matrix, key) => matrix.map((row) => dot(row, key));
  const norm = (vector) => Math.hypot(...vector);

  function stateTrace(count, parameters) {
    const correlated = parameters.keys === "overlap";
    const keys = {A: [1, 0, 0, 0], B: correlated ? [.6, .8, 0, 0] : [0, 1, 0, 0], C: correlated ? [0, .6, .8, 0] : [0, 0, 1, 0]};
    let state = zero();
    const normalizer = [0, 0, 0, 0];
    let result = {before: zero(), faded: zero(), update: zero(), after: zero(), key: [0, 0, 0, 0], target: [0, 0, 0, 0], prediction: [0, 0, 0, 0], residual: [0, 0, 0, 0], output: [0, 0, 0, 0]};
    for (let index = 0; index < count; index++) {
      const key = keys[sequence[index]];
      const target = targets[index];
      const alpha = parameters.rule === "gated-delta" ? parameters.alpha : 1;
      const beta = parameters.rule === "linear" ? 1 : parameters.beta;
      const faded = state.map((row) => row.map((value) => alpha * value));
      const prediction = read(faded, key);
      const residual = parameters.rule === "linear" ? target : target.map((value, i) => value - prediction[i]);
      const update = residual.map((value) => key.map((component) => beta * value * component));
      const after = faded.map((row, i) => row.map((value, j) => value + update[i][j]));
      key.forEach((value, i) => { normalizer[i] += value; });
      const output = read(after, key).map((value) => parameters.rule === "linear" ? value / (dot(normalizer, key) + 1e-9) : value);
      result = {before: state, faded, update, after, key, target, prediction, residual, output};
      state = after;
    }
    return result;
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function renderMatrix(matrix, name) {
    const wrapper = element("div", "matrix-stage");
    const heading = element("h4", "", name);
    const table = element("table", "state-grid");
    table.setAttribute("aria-label", name + "，行是 value 维度，列是 key 维度");
    const body = table.createTBody();
    matrix.forEach((row) => {
      const line = body.insertRow();
      row.forEach((value) => {
        const cell = line.insertCell();
        cell.textContent = value.toFixed(2);
        const strength = Math.min(1, Math.abs(value));
        cell.className = value < 0 ? "negative" : "positive";
        cell.style.setProperty("--strength", .04 + strength * .55);
        cell.title = value.toPrecision(7);
      });
    });
    wrapper.append(heading, table);
    return wrapper;
  }

  function renderVector(label, vector) {
    const wrapper = element("div", "state-vector");
    wrapper.append(element("span", "vector-label", label));
    vector.forEach((value) => wrapper.append(element("span", "vector-value", value.toFixed(2))));
    return wrapper;
  }

  for (const figure of document.querySelectorAll("[data-state-matrix]")) {
    const form = figure.querySelector("form");
    const matrices = figure.querySelector("[data-matrices]");
    const vectors = figure.querySelector("[data-vectors]");
    const status = figure.querySelector("[data-state-status]");
    const next = figure.querySelector("[data-state-next]");
    const previous = figure.querySelector("[data-state-prev]");
    const tokens = figure.querySelector("[data-tokens]");
    const tokenNodes = sequence.map((key, index) => {
      const token = element("button", "state-token", "键 " + key);
      token.type = "button";
      token.setAttribute("aria-label", "读到第 " + (index + 1) + " 个 token，键 " + key);
      token.addEventListener("click", () => { count = index + 1; render(); });
      tokens.append(token);
      return token;
    });
    let count = 0;

    function render() {
      const parameters = {
        alpha: Number(form.elements.alpha.value), beta: Number(form.elements.beta.value),
        rule: form.elements.rule.value, keys: form.elements.keys.value
      };
      for (const control of form.querySelectorAll("input[type=range]")) {
        form.querySelector('output[for="' + control.id + '"]').value = Number(control.value).toFixed(2);
      }
      const result = stateTrace(count, parameters);
      const linear = parameters.rule === "linear";
      const decay = parameters.rule === "gated-delta";
      form.elements.alpha.disabled = !decay;
      form.elements.beta.disabled = linear;
      matrices.replaceChildren(
        renderMatrix(result.before, "上一时刻 Mₜ₋₁"),
        renderMatrix(result.faded, decay ? "衰减后 αMₜ₋₁" : "保留旧状态"),
        renderMatrix(result.update, linear ? "写入外积 vkᵀ" : "校正量 βδkᵀ"),
        renderMatrix(result.after, "更新后 Mₜ")
      );
      vectors.replaceChildren(
        renderVector("当前 key · k", result.key), renderVector("目标 value · v", result.target),
        renderVector("旧预测 · Fk", result.prediction), renderVector(linear ? "本次写入 value" : "残差 · δ=v−Fk", result.residual),
        renderVector(linear ? "归一化读取" : "更新后读取 Mₜk", result.output)
      );
      tokenNodes.forEach((node, index) => {
        node.classList.toggle("done", index < count);
        node.classList.toggle("current", index === count - 1);
        node.setAttribute("aria-pressed", String(index === count - 1));
      });
      next.disabled = count === sequence.length;
      previous.disabled = count === 0;
      const error = norm(result.output.map((value, i) => value - result.target[i]));
      status.textContent = count === 0 ? "点击下一个 token 开始。四张矩阵均从 0 初始化。" :
        "已读取 " + count + " / " + sequence.length + " 个 token，本轮写入键 " + sequence[count - 1] + "。更新后对当前 key 的读取误差为 " + error.toFixed(4) + "。" +
        (linear ? "累加写入会混合历史内容，读取按累计键相似度归一化。" : "当 β=1 且 key 为单位向量时，当前键方向的读取会等于目标 value。相似键方向仍可能相互影响。");
      figure.dataset.stateStep = String(count);
      figure.dataset.stateReady = "true";
      figure.dispatchEvent(new CustomEvent("state-matrix-update", {bubbles: true, detail: {count, parameters, result}}));
    }
    next.addEventListener("click", () => { count++; render(); });
    previous.addEventListener("click", () => { count--; render(); });
    figure.querySelector("[data-state-reset]").addEventListener("click", () => { count = 0; render(); });
    form.addEventListener("input", render);
    form.addEventListener("submit", (event) => event.preventDefault());
    render();
  }
})();
