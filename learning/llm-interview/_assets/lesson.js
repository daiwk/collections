(() => {
  "use strict";

  for (const node of document.querySelectorAll("[data-latex]")) {
    try {
      window.katex.render(node.dataset.latex, node, {
        displayMode: node.dataset.display !== "inline",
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

})();

// coding-practice counterpart loader (managed by learning/link_code.py)
(() => {
  // study.js is also required by the offline Node lecture renderer.
  if (typeof document === 'undefined') return;
  const script = document.createElement('script');
  script.src = new URL('code-links.js?v=d2a483e0d835b05f', document.currentScript.src).href;
  document.head.append(script);
})();
