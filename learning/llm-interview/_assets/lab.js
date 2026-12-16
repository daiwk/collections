(() => {
  "use strict";

  const formatters = new Map();

  function fmt(number, digits = 2) {
    if (!formatters.has(digits)) {
      formatters.set(digits, new Intl.NumberFormat("zh-CN", {maximumFractionDigits: digits}));
    }
    return formatters.get(digits).format(number);
  }

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = String(text);
    if (className) node.className = className;
    return node;
  }

  function renderMetrics(metrics) {
    const list = element("dl", undefined, "metrics");
    for (const [label, value] of metrics) {
      const metric = element("div");
      metric.append(element("dt", label), element("dd", value));
      list.append(metric);
    }
    return list;
  }

  function renderBars({title, items, unit = ""}) {
    const chart = element("figure", undefined, "bar-chart");
    chart.append(element("figcaption", title));
    const values = items.map(([, value]) => value);
    if (values.some((value) => !Number.isFinite(value))) throw new Error("条形图需要有限数值");
    const minimum = Math.min(0, ...values);
    const maximum = Math.max(0, ...values);
    const domain = maximum - minimum || 1;
    const zero = -100 * minimum / domain;
    for (const [label, value] of items) {
      const row = element("div", undefined, "bar-row");
      const scale = element("span", undefined, "bar-scale");
      const fill = element("span", undefined, value < 0 ? "bar-fill negative" : "bar-fill");
      scale.setAttribute("aria-hidden", "true");
      fill.style.left = Math.min(zero, 100 * (value - minimum) / domain) + "%";
      fill.style.width = (100 * Math.abs(value) / domain) + "%";
      scale.append(fill);
      if (minimum < 0 && maximum > 0) {
        const origin = element("span", undefined, "bar-origin");
        origin.style.left = zero + "%";
        scale.append(origin);
      }
      const digits = value !== 0 && Math.abs(value) < .01 ? 6 : 3;
      const precise = value !== 0 && Math.abs(value) < .000001 ? value.toExponential(2) : fmt(value, digits);
      const display = precise + (unit ? " " + unit : "");
      row.append(element("span", label), scale, element("span", display, "bar-value"));
      chart.append(row);
    }
    return chart;
  }

  function renderTable({headers, rows}) {
    const scroll = element("div", undefined, "table-scroll");
    scroll.tabIndex = 0;
    scroll.setAttribute("role", "region");
    scroll.setAttribute("aria-label", "实验数据表，可横向滚动");
    const table = element("table", undefined, "lab-table");
    const head = table.createTHead().insertRow();
    for (const label of headers) {
      const header = element("th", label);
      header.scope = "col";
      head.append(header);
    }
    const body = table.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      for (const value of values) row.insertCell().textContent = String(value);
    }
    scroll.append(table);
    return scroll;
  }

  function bindLab(form, experiment) {
    const results = form.parentElement.querySelector(".lab-results");
    const controls = [...form.querySelectorAll("input, select")];
    const outputs = new Map([...form.querySelectorAll("output")].map((output) => [output.htmlFor.value, output]));
    function run() {
      try {
        const params = Object.create(null);
        for (const control of controls) {
          if (control.type === "range") {
            const output = outputs.get(control.id);
            params[control.name] = control.valueAsNumber;
            output.value = control.value + (output.dataset.unit ? " " + output.dataset.unit : "");
            control.setAttribute("aria-valuetext", output.value);
          } else {
            params[control.name] = control.value;
          }
        }
        const {metrics, bars, table, note} = experiment(params, fmt);
        const content = [renderMetrics(metrics)];
        if (bars) content.push(renderBars(bars));
        if (table) content.push(renderTable(table));
        if (note) content.push(element("p", note, "lab-note"));
        results.replaceChildren(...content);
      } catch (error) {
        console.error(error);
        results.replaceChildren(element("p", "实验计算出错。可恢复默认参数后重试。", "lab-error"));
      }
    }

    form.addEventListener("input", run);
    form.addEventListener("submit", (event) => event.preventDefault());
    form.addEventListener("reset", () => requestAnimationFrame(run));

    run();
  }

  bindLab(document.getElementById("lab-controls"), window.runLearningExperiment);
  const second = document.getElementById("second-lab-controls");
  if (second) bindLab(second, window.runSecondExperiment);

  for (const question of document.querySelectorAll(".quiz-question")) {
    const feedback = question.querySelector(".feedback");
    const explanation = question.querySelector(".explanation");
    question.addEventListener("change", (event) => {
      const correct = event.target.value === question.dataset.answer;
      feedback.textContent = correct ? "答对了。" : "这个选项有误。";
      feedback.classList.toggle("correct", correct);
      explanation.hidden = false;
    });
  }
})();
