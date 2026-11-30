(() => {
  "use strict";

  for (const figure of document.querySelectorAll("[data-sketch]")) {
    const canvas = figure.querySelector("canvas");
    const slider = figure.querySelector("input");
    const output = figure.querySelector("output");
    const caption = figure.querySelector("[data-caption]");
    const context = canvas.getContext("2d");
    const kind = figure.dataset.sketch;
    const dark = matchMedia("(prefers-color-scheme: dark)");

    function draw() {
      const scale = Math.max(1, devicePixelRatio || 1);
      const width = Math.min(canvas.clientWidth, 820);
      const compact = width < 500;
      const height = compact ? 285 : 260;
      canvas.width = width * scale;
      canvas.height = height * scale;
      canvas.style.height = height + "px";
      context.scale(scale, scale);
      context.clearRect(0, 0, width, height);
      const ink = dark.matches ? "#e6eef2" : "#12212b";
      const muted = dark.matches ? "#a3b7c2" : "#536976";
      const teal = dark.matches ? "#57c5ce" : "#0b7780";
      const amber = dark.matches ? "#f0b63c" : "#b47a12";
      const paper = dark.matches ? "#16252e" : "#fff";
      const soft = dark.matches ? "#203e48" : "#e3f2f1";
      const grid = dark.matches ? "#324955" : "#d0dfe5";
      const rawValue = Number(slider.value);
      const value = kind === "heads" ? [1, 2, 4, 8][rawValue] : rawValue;
      output.value = String(value);
      slider.setAttribute("aria-valuetext", String(value));

      function text(label, x, y, color = ink, size = 13, align = "left") {
        context.fillStyle = color;
        context.font = size + 'px system-ui, "PingFang SC", sans-serif';
        context.textAlign = align;
        context.fillText(label, x, y);
      }
      function box(x, y, w, h, fill, label = "") {
        context.fillStyle = fill;
        context.beginPath();
        context.roundRect(x, y, w, h, 5);
        context.fill();
        context.strokeStyle = grid;
        context.stroke();
        if (label) text(label, x + w / 2, y + h / 2 + 4, ink, 12, "center");
      }
      function arrow(x1, y1, x2, y2, color = teal) {
        context.strokeStyle = color;
        context.lineWidth = 1.6;
        const angle = Math.atan2(y2 - y1, x2 - x1);
        context.beginPath();
        context.moveTo(x1, y1);
        context.lineTo(x2, y2);
        context.lineTo(x2 - 7 * Math.cos(angle - .45), y2 - 7 * Math.sin(angle - .45));
        context.moveTo(x2, y2);
        context.lineTo(x2 - 7 * Math.cos(angle + .45), y2 - 7 * Math.sin(angle + .45));
        context.stroke();
      }
      if (kind === "attention") {
        const names = ["小猫", "坐在", "蓝色", "垫子", "上面", "睡觉"];
        const size = Math.min(30, (width - 90) / 6);
        const left = (width - 6 * size) / 2 + 12;
        const top = 53;
        text("列代表被读取的历史位置", left + size * 3, 19, muted, 12, "center");
        const row = value - 1;
        for (let i = 0; i < 6; i++) {
          text(String(i + 1), left + i * size + size / 2, 42, muted, 12, "center");
          text(String(i + 1), left - 13, top + i * size + size / 2 + 4, muted, 12, "right");
          for (let j = 0; j < 6; j++) {
            const active = i === row && j <= i;
            box(left + j * size, top + i * size, size - 3, size - 3, active ? teal : j > i ? paper : soft);
            if (i === row && j > i) text("×", left + j * size + size / 2, top + i * size + size / 2 + 4, amber, 15, "center");
          }
        }
        caption.textContent = "当前位置是第 " + value + " 个 token「" + names[row] + "」。青色一行表示它能读取的 " + value + " 个位置，× 表示未来位置被屏蔽。方格只表示可见性，具体注意力权重由 Q 与 K 决定。";
      } else if (kind === "heads") {
        const heads = value;
        const qx = width * .2;
        const kx = width * .73;
        text("8 个查询头 Q", qx, 18, ink, 13, "center");
        text(heads + " 个共享 KV 头", kx, 18, ink, 13, "center");
        for (let i = 0; i < 8; i++) {
          const y = 36 + i * 26;
          box(qx - 29, y, 58, 21, soft, "Q" + (i + 1));
          const target = Math.floor(i * heads / 8);
          const ky = 36 + (target + .5) * 208 / heads - 12;
          arrow(qx + 31, y + 10, kx - 35, ky + 11);
        }
        for (let j = 0; j < heads; j++) box(kx - 33, 36 + (j + .5) * 208 / heads - 12, 66, 24, soft, "KV" + (j + 1));
        caption.textContent = "8 个查询头保持不变，共用 " + heads + " 个 KV 头。每 " + (8 / heads) + " 个查询头读取同一组 K/V。该示例的 KV 头必须整除 8，实验只允许 1、2、4、8。";
      } else if (kind === "lora") {
        const rank = value;
        const left = compact ? 4 : 30;
        const cell = Math.min(18, (width - 80) / 20);
        const xA = left + cell * 8 + 30;
        const xB = xA + 4 * cell + 30;
        text("ΔW", left + 4 * cell, 25, teal, 16, "center");
        text("B", xA + rank * cell / 2, 25, teal, 16, "center");
        text("A", xB + 4 * cell, 25, teal, 16, "center");
        for (let row = 0; row < 8; row++) for (let col = 0; col < 8; col++) box(left + col * cell, 45 + row * cell, cell - 2, cell - 2, soft);
        for (let row = 0; row < 8; row++) for (let col = 0; col < rank; col++) box(xA + col * cell, 45 + row * cell, cell - 2, cell - 2, soft);
        for (let row = 0; row < rank; row++) for (let col = 0; col < 8; col++) box(xB + col * cell, 45 + row * cell, cell - 2, cell - 2, soft);
        text("=", left + 8 * cell + 19, 85, ink, 20, "center");
        text("×", xB - 16, 85, ink, 18, "center");
        text("8 × 8 = 64 项", left, 220, muted, 12);
        text("两小矩阵共 " + (16 * rank) + " 项", xA, 220, teal, 12);
        caption.textContent = "把 8×8 的增量矩阵写成 8×" + rank + " 与 " + rank + "×8 的乘积，需要学习 " + (16 * rank) + " 个元素。秩增大提供更多表达空间，也增加训练状态。基座权重仍需存储。";
      } else if (kind === "moe") {
        const xInput = width * .14;
        const xRoute = width * .43;
        const xExpert = width * .8;
        box(xInput - 35, 108, 70, 34, soft, "一个 token");
        box(xRoute - 35, 108, 70, 34, soft, "路由器");
        arrow(xInput + 36, 125, xRoute - 37, 125);
        for (let i = 0; i < 4; i++) {
          const y = 35 + i * 52;
          const active = i < value;
          box(xExpert - 35, y, 70, 34, active ? soft : paper, "专家 " + (i + 1));
          if (active) arrow(xRoute + 37, 125, xExpert - 37, y + 17);
        }
        caption.textContent = "该 token 选择了 " + value + " 个专家。连线表示本轮执行的专家路径。未选中的专家参数仍保存在模型中，实际跨设备路由还会产生通信。";
      } else if (kind === "pages") {
        const blocks = Math.ceil(value / 4);
        text("逻辑 token 序列", 8, 22, ink, 14);
        const cell = Math.min(32, (width - 22) / 12);
        for (let i = 0; i < 12; i++) box(8 + i * cell, 40, cell - 3, 31, i < value ? soft : paper, i < value ? String(i + 1) : "");
        text("每块 4 个位置，按块映射到显存", 8, 110, muted, 12);
        const slots = [2, 0, 3];
        const blockW = (width - 38) / 4;
        for (let slot = 0; slot < 4; slot++) {
          box(8 + slot * (blockW + 7), 157, blockW, 51, paper);
          text("物理块 " + slot, 8 + slot * (blockW + 7) + blockW / 2, 233, muted, 11, "center");
        }
        for (let block = 0; block < blocks; block++) {
          const slot = slots[block];
          const x = 8 + slot * (blockW + 7);
          box(x, 157, blockW, 51, soft, "逻辑块 " + block);
          arrow(8 + (block * 4 + 2) * cell, 76, x + blockW / 2, 150);
        }
        caption.textContent = value + " 个 token 使用 " + blocks + " 个物理块，共占 " + (blocks * 4) + " 个位置。尾块有 " + (blocks * 4 - value) + " 个空位。箭头表达逻辑到物理的映射，块可放在不相邻的显存位置。";
      }
    }

    slider.addEventListener("input", draw);
    new ResizeObserver(draw).observe(canvas);
    dark.addEventListener("change", draw);
    draw();
  }
})();
