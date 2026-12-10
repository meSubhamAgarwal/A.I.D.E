/* Reusable Cloud Brain Results block renderer registry (DOM + inline SVG via createElement/textContent only). */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const CHART_PALETTE = ["#7dd3fc", "#f59e0b", "#a78bfa", "#34d399", "#fb7185", "#e2e8f0"];
  const _registry = Object.create(null);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => {
        if (attrs[k] !== undefined && attrs[k] !== null) {
          node.setAttribute(k, String(attrs[k]));
        }
      });
    }
    return node;
  }

  function appendMarkdownBoldLine(parent, text) {
    const str = String(text || "");
    const re = /\*\*([^*]+)\*\*/g;
    let lastIdx = 0;
    let match = null;
    while ((match = re.exec(str)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(str.slice(lastIdx, match.index)));
      }
      const strong = document.createElement("strong");
      strong.textContent = match[1];
      parent.appendChild(strong);
      lastIdx = re.lastIndex;
    }
    if (lastIdx < str.length) {
      parent.appendChild(document.createTextNode(str.slice(lastIdx)));
    }
  }

  function formatCompactNumber(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "0";
    const abs = Math.abs(n);
    if (abs >= 1e9) return `${(n / 1e9).toFixed(1).replace(/\.0$/, "")}B`;
    if (abs >= 1e6) return `${(n / 1e6).toFixed(1).replace(/\.0$/, "")}M`;
    if (abs >= 1e3) return `${(n / 1e3).toFixed(1).replace(/\.0$/, "")}K`;
    if (Number.isInteger(n)) return String(n);
    return Number(n.toFixed(2)).toString();
  }

  function truncateLabel(s, maxChars) {
    const str = String(s || "");
    return str.length > maxChars ? `${str.slice(0, maxChars - 1)}…` : str;
  }

  function copyPlainText(text, btn) {
    const finish = () => {
      if (!btn) return;
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(finish).catch(() => fallbackCopy(text, finish));
    } else {
      fallbackCopy(text, finish);
    }
  }

  function fallbackCopy(text, onDone) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.className = "sr-copy-buffer";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_) {
      // Ignore copy failure in headless environment
    }
    document.body.removeChild(ta);
    if (onDone) onDone();
  }

  function renderTextBlock(block) {
    const card = el("article", "card result-block result-text-block");
    if (block.title) {
      const hdr = el("div", "card-header");
      hdr.appendChild(el("span", "card-kicker", block.title));
      card.appendChild(hdr);
    }
    const body = el("div", "result-md-body");
    const lines = String(block.markdown_lite || "").split(/\r?\n/);
    let ul = null;
    lines.forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) {
        ul = null;
        return;
      }
      if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!ul) {
          ul = el("ul", "result-md-list");
          body.appendChild(ul);
        }
        const li = document.createElement("li");
        appendMarkdownBoldLine(li, line.slice(2).trim());
        ul.appendChild(li);
      } else {
        ul = null;
        const p = document.createElement("p");
        appendMarkdownBoldLine(p, line);
        body.appendChild(p);
      }
    });
    card.appendChild(body);
    return card;
  }

  function formatTableAsText(block) {
    const cols = Array.isArray(block.columns) ? block.columns : [];
    const rows = Array.isArray(block.rows) ? block.rows : [];
    const lines = [];
    if (block.title) lines.push(String(block.title));
    lines.push(cols.map((c) => String(c)).join("\t"));
    rows.forEach((r) => {
      lines.push((Array.isArray(r) ? r : []).map((cell) => String(cell ?? "")).join("\t"));
    });
    if (block.verdict) lines.push(`Verdict: ${block.verdict}`);
    if (block.note) lines.push(`Note: ${block.note}`);
    return lines.join("\n");
  }

  function renderTableBlock(block) {
    const card = el("article", "card result-block result-table-block");
    const hdr = el("div", "card-header");
    hdr.appendChild(el("span", "card-kicker", block.title || "COMPARISON"));

    const copyBtn = el("button", "btn-secondary result-copy-btn", "Copy as text");
    copyBtn.type = "button";
    copyBtn.addEventListener("click", () => copyPlainText(formatTableAsText(block), copyBtn));
    hdr.appendChild(copyBtn);
    card.appendChild(hdr);

    const wrap = el("div", "result-table-wrap");
    const table = el("table", "result-table");
    const thead = document.createElement("thead");
    const trHead = document.createElement("tr");
    (block.columns || []).forEach((col) => {
      const th = document.createElement("th");
      th.textContent = String(col ?? "");
      trHead.appendChild(th);
    });
    thead.appendChild(trHead);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    (block.rows || []).forEach((row) => {
      const tr = document.createElement("tr");
      (Array.isArray(row) ? row : []).forEach((cell) => {
        const td = document.createElement("td");
        if (typeof cell === "number") td.className = "num-cell";
        td.textContent = String(cell ?? "");
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    card.appendChild(wrap);

    if (block.verdict) {
      const vBox = el("div", "result-verdict");
      vBox.appendChild(el("strong", "result-verdict-tag", "Verdict: "));
      vBox.appendChild(document.createTextNode(String(block.verdict)));
      card.appendChild(vBox);
    }

    const footParts = [];
    if (block.note) footParts.push(String(block.note));
    footParts.push("Verify AI-generated data.");
    card.appendChild(el("p", "result-footnote", footParts.join(" • ")));
    return card;
  }

  function renderBarOrLineSvg(block) {
    const kind = block.kind === "line" ? "line" : "bar";
    const labels = Array.isArray(block.labels) ? block.labels : [];
    const series = Array.isArray(block.series) ? block.series : [];
    const unit = block.unit ? ` (${block.unit})` : "";

    const W = 560;
    const H = 260;
    const padL = 56;
    const padR = 20;
    const padT = 24;
    const padB = 54;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let minVal = 0;
    let maxVal = 0;
    series.forEach((s) => {
      (s.values || []).forEach((v) => {
        const n = Number(v);
        if (Number.isFinite(n)) {
          if (n < minVal) minVal = n;
          if (n > maxVal) maxVal = n;
        }
      });
    });
    if (maxVal === minVal) maxVal = minVal + 1;
    const span = maxVal - minVal;

    const svg = svgEl("svg", {
      class: "result-chart-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": String(block.title || "Chart"),
    });

    // Horizontal gridlines & Y-axis labels (0%, 50%, 100%)
    [0, 0.5, 1].forEach((frac) => {
      const val = minVal + span * frac;
      const y = padT + plotH - frac * plotH;
      svg.appendChild(
        svgEl("line", {
          x1: padL,
          y1: y.toFixed(1),
          x2: W - padR,
          y2: y.toFixed(1),
          stroke: "rgba(255,255,255,0.12)",
          "stroke-width": 1,
        })
      );
      const t = svgEl("text", {
        x: padL - 8,
        y: (y + 4).toFixed(1),
        fill: "#a0a6b8",
        "font-size": 10.5,
        "text-anchor": "end",
      });
      t.textContent = formatCompactNumber(val);
      svg.appendChild(t);
    });

    // Axes lines
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + plotH,
        stroke: "rgba(255,255,255,0.28)",
        "stroke-width": 1,
      })
    );
    const zeroFrac = minVal < 0 && maxVal > 0 ? (0 - minVal) / span : 0;
    const zeroY = padT + plotH - zeroFrac * plotH;
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: zeroY.toFixed(1),
        x2: W - padR,
        y2: zeroY.toFixed(1),
        stroke: "rgba(255,255,255,0.28)",
        "stroke-width": 1,
      })
    );

    const nCats = Math.max(1, labels.length);
    const catW = plotW / nCats;

    // X-axis labels
    labels.forEach((lbl, idx) => {
      const cx = padL + catW * (idx + 0.5);
      const tx = svgEl("text", {
        x: cx.toFixed(1),
        y: padT + plotH + 18,
        fill: "#d4d8e4",
        "font-size": 10.5,
        "text-anchor": "middle",
      });
      tx.textContent = truncateLabel(lbl, nCats > 7 ? 9 : 13);
      svg.appendChild(tx);
    });

    if (unit) {
      const ut = svgEl("text", {
        x: padL,
        y: 13,
        fill: "#a0a6b8",
        "font-size": 10,
      });
      ut.textContent = unit.trim();
      svg.appendChild(ut);
    }

    if (kind === "bar") {
      const nSer = Math.max(1, series.length);
      const groupW = Math.min(catW * 0.76, 84);
      const barW = Math.max(8, (groupW - (nSer - 1) * 4) / nSer);
      series.forEach((s, si) => {
        const color = CHART_PALETTE[si % CHART_PALETTE.length];
        (s.values || []).forEach((rawV, ci) => {
          const val = Number(rawV) || 0;
          const valY = padT + plotH - ((val - minVal) / span) * plotH;
          const topY = Math.min(valY, zeroY);
          const barH = Math.max(2, Math.abs(zeroY - valY));
          const x = padL + catW * (ci + 0.5) - groupW / 2 + si * (barW + 4);
          svg.appendChild(
            svgEl("rect", {
              x: x.toFixed(1),
              y: topY.toFixed(1),
              width: barW.toFixed(1),
              height: barH.toFixed(1),
              rx: 3,
              fill: color,
            })
          );
          if (nCats * nSer <= 18) {
            const vt = svgEl("text", {
              x: (x + barW / 2).toFixed(1),
              y: Math.max(11, topY - 4).toFixed(1),
              fill: "#eef0f6",
              "font-size": 9.5,
              "text-anchor": "middle",
            });
            vt.textContent = formatCompactNumber(val);
            svg.appendChild(vt);
          }
        });
      });
    } else {
      series.forEach((s, si) => {
        const color = CHART_PALETTE[si % CHART_PALETTE.length];
        const pts = [];
        (s.values || []).forEach((rawV, ci) => {
          const val = Number(rawV) || 0;
          const x = padL + catW * (ci + 0.5);
          const y = padT + plotH - ((val - minVal) / span) * plotH;
          pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
        });
        if (pts.length > 1) {
          svg.appendChild(
            svgEl("polyline", {
              points: pts.join(" "),
              fill: "none",
              stroke: color,
              "stroke-width": 2.4,
              "stroke-linecap": "round",
              "stroke-linejoin": "round",
            })
          );
        }
        (s.values || []).forEach((rawV, ci) => {
          const val = Number(rawV) || 0;
          const x = padL + catW * (ci + 0.5);
          const y = padT + plotH - ((val - minVal) / span) * plotH;
          svg.appendChild(svgEl("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 3.6, fill: color }));
          if (nCats * series.length <= 16) {
            const vt = svgEl("text", {
              x: x.toFixed(1),
              y: Math.max(11, y - 7).toFixed(1),
              fill: "#eef0f6",
              "font-size": 9.5,
              "text-anchor": "middle",
            });
            vt.textContent = formatCompactNumber(val);
            svg.appendChild(vt);
          }
        });
      });
    }

    return svg;
  }

  function renderPieSvg(block) {
    const labels = Array.isArray(block.labels) ? block.labels : [];
    const firstSeries = Array.isArray(block.series) && block.series[0] ? block.series[0] : { values: [] };
    const values = (firstSeries.values || []).map((v) => Math.max(0, Number(v) || 0));
    const total = values.reduce((acc, v) => acc + v, 0) || 1;

    const W = 520;
    const H = 250;
    const cx = 140;
    const cy = 125;
    const r = 88;

    const svg = svgEl("svg", {
      class: "result-chart-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": String(block.title || "Pie chart"),
    });

    let angle = -Math.PI / 2;
    labels.forEach((lbl, idx) => {
      const val = values[idx] || 0;
      const frac = val / total;
      const color = CHART_PALETTE[idx % CHART_PALETTE.length];
      if (frac > 0) {
        if (frac >= 0.9999) {
          svg.appendChild(svgEl("circle", { cx, cy, r, fill: color }));
        } else {
          const endAngle = angle + frac * Math.PI * 2;
          const x1 = cx + r * Math.cos(angle);
          const y1 = cy + r * Math.sin(angle);
          const x2 = cx + r * Math.cos(endAngle);
          const y2 = cy + r * Math.sin(endAngle);
          const largeArc = frac > 0.5 ? 1 : 0;
          const d = `M ${cx} ${cy} L ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} Z`;
          svg.appendChild(svgEl("path", { d, fill: color, stroke: "#101218", "stroke-width": 1.5 }));
          angle = endAngle;
        }
      }
      // Side legend row inside SVG
      const ly = 34 + idx * 18;
      if (ly < H - 12) {
        svg.appendChild(svgEl("rect", { x: 262, y: ly - 9, width: 10, height: 10, rx: 2, fill: color }));
        const lt = svgEl("text", { x: 280, y: ly, fill: "#e4e6ed", "font-size": 11 });
        const pct = Math.round(frac * 100);
        const unitStr = block.unit ? ` ${block.unit}` : "";
        lt.textContent = `${truncateLabel(lbl, 16)}: ${formatCompactNumber(val)}${unitStr} (${pct}%)`;
        svg.appendChild(lt);
      }
    });

    return svg;
  }

  function renderChartBlock(block) {
    const card = el("article", "card result-block result-chart-block");
    const hdr = el("div", "card-header");
    hdr.appendChild(el("span", "card-kicker", block.title || "CHART"));
    hdr.appendChild(el("span", "chip", String(block.kind || "bar").toUpperCase()));
    card.appendChild(hdr);

    const chartWrap = el("div", "result-chart-wrap");
    chartWrap.appendChild(block.kind === "pie" ? renderPieSvg(block) : renderBarOrLineSvg(block));
    card.appendChild(chartWrap);

    if (block.kind !== "pie" && Array.isArray(block.series) && block.series.length) {
      const legend = el("div", "result-legend");
      block.series.forEach((s, idx) => {
        const item = el("span", "result-legend-item");
        const swatch = el("span", "result-legend-swatch");
        swatch.setAttribute("data-series-idx", String(idx % 6));
        item.appendChild(swatch);
        item.appendChild(el("span", "", String(s.name || `Series ${idx + 1}`)));
        legend.appendChild(item);
      });
      card.appendChild(legend);
    }

    const footParts = [];
    if (block.note) footParts.push(String(block.note));
    footParts.push("Verify AI-generated data.");
    card.appendChild(el("p", "result-footnote", footParts.join(" • ")));
    return card;
  }

  function registerBlockRenderer(type, handler) {
    if (typeof type === "string" && typeof handler === "function") {
      _registry[type] = handler;
    }
  }

  function renderBlock(block) {
    if (!block || typeof block !== "object") {
      return el("article", "card result-block", "Unsupported result block.");
    }
    const handler = _registry[block.type];
    if (!handler) {
      return el("article", "card result-block", `Unknown block type: ${String(block.type || "")}`);
    }
    return handler(block);
  }

  function renderResultInto(container, result) {
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);
    if (!result || !Array.isArray(result.blocks) || !result.blocks.length) {
      const empty = el(
        "div",
        "transcript-empty",
        "No structured tables or charts yet. Enable Cloud Brain in Settings and ask for a comparison or chart."
      );
      container.appendChild(empty);
      return;
    }
    result.blocks.forEach((blk) => {
      container.appendChild(renderBlock(blk));
    });
  }

  registerBlockRenderer("text", renderTextBlock);
  registerBlockRenderer("table", renderTableBlock);
  registerBlockRenderer("chart", renderChartBlock);

  global.renderBlock = renderBlock;
  global.AideResultsRenderer = {
    registerBlockRenderer,
    renderBlock,
    renderResultInto,
  };
})(window);
