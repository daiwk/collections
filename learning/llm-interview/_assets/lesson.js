(() => {
  "use strict";

  for (const node of document.querySelectorAll("[data-latex]")) {
    try {
      window.katex.render(node.dataset.latex, node, {
        displayMode: true,
        output: "htmlAndMathml",
        throwOnError: true,
        trust: false,
        strict: "error"
      });
      node.dataset.mathReady = "true";
    } catch (error) {
      console.error("Formula rendering failed", error);
      node.classList.add("math-error");
      node.setAttribute("aria-label", "公式排版失败，显示 LaTeX 源码");
    }
  }

  for (const figure of document.querySelectorAll("[data-diagram]")) {
    const steps = [...figure.querySelectorAll("[data-step]")];
    const details = [...figure.querySelectorAll(".step-detail")];
    const previous = figure.querySelector("[data-prev]");
    const next = figure.querySelector("[data-next]");
    const expand = figure.querySelector("[data-all]");
    const position = figure.querySelector("[data-position]");
    const compare = figure.querySelector(".diagram-compare");
    let current = 0;
    let expanded = false;

    function show() {
      steps.forEach((step, index) => {
        step.classList.toggle("active", index === current);
        step.setAttribute("aria-expanded", String(expanded || index === current));
        if (index === current) step.setAttribute("aria-current", "step");
        else step.removeAttribute("aria-current");
        details[index].hidden = !expanded && index !== current;
      });
      previous.disabled = current === 0;
      next.disabled = current === steps.length - 1;
      position.textContent = (current + 1) + " / " + steps.length;
      expand.textContent = expanded ? "逐步查看" : "展开全图";
    }

    function select(index) {
      current = index;
      expanded = false;
      show();
    }

    steps.forEach((step, index) => step.addEventListener("click", () => select(index)));
    previous.addEventListener("click", () => select(current - 1));
    next.addEventListener("click", () => select(current + 1));
    expand.addEventListener("click", () => {
      expanded = !expanded;
      show();
    });
    if (compare) {
      previous.textContent = "上一项";
      next.textContent = "下一项";
    }
    figure.querySelector(".diagram-controls").hidden = false;
    show();
  }
})();
