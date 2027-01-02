import { el, usd } from "./dom.js";

const RIGHT = 32, AXIS = 32, NARROW = 620;

const diamond = (x, y) => `M${x} ${y - 8}L${x + 8} ${y}L${x} ${y + 8}L${x - 8} ${y}Z`;

/** One row per flow: what it really caused (with its range) next to what attribution claims. */
export function effectChart(results, { reveal = false } = {}) {
  const claims = results.some((r) => r.attributed !== null);
  const key = (shape, label) => el("span", {},
    el("svg", { viewBox: "0 0 18 18", "aria-hidden": "true" }, shape), label);
  const tip = el("div", { class: "tip", hidden: "" });
  const plot = el("div", { class: "plot" });
  // Redrawn at the real width, so text stays readable on a phone.
  let drawn = 0;
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (!width || width === drawn) return;
    drawn = width;
    plot.replaceChildren(draw(results, width, reveal, tip), tip);
  }).observe(plot);

  return el("figure", { class: "chart" },
    el("figcaption", {}, "Sales from shoppers who got each flow"),
    el("div", { class: "legend" },
      key(el("circle", { class: "dot", cx: 9, cy: 9, r: 7 }), "Really caused, with likely range"),
      claims ? key(el("rect", { class: "claim", x: 2, y: 2, width: 14, height: 14 }), "Attribution claims") : null,
      reveal ? key(el("path", { class: "truth", d: diamond(9, 9) }), "True answer") : null),
    plot);
}

function draw(results, width, reveal, tip) {
  const narrow = width < NARROW;
  const row = narrow ? 64 : 48, left = narrow ? 28 : 260;
  const values = results.flatMap((r) => [0, r.low, r.high, r.attributed ?? 0, reveal ? r.truth ?? 0 : 0]);
  const { ticks, low, high } = axis(Math.min(...values), Math.max(...values), narrow ? 4 : 6);
  const x = (v) => left + ((v - low) / (high - low)) * (width - left - RIGHT);
  const height = results.length * row;

  return el("svg", { viewBox: `0 0 ${width} ${height + AXIS}`, role: "group", "aria-label": "Sales by flow" },
    ticks.map((t) => [
      el("line", { class: t === 0 ? "zero" : "grid", x1: x(t), x2: x(t), y1: 0, y2: height }),
      el("text", { class: "tick", x: x(t), y: height + 22, "text-anchor": "middle" }, usd(t)),
    ]),
    results.map((r, i) => {
      const top = i * row, y = top + (narrow ? 44 : row / 2);
      const facts = [`Really caused ${usd(r.caused)}`, `Likely ${usd(r.low)} to ${usd(r.high)}`];
      if (r.attributed !== null) facts.push(`Attribution claims ${usd(r.attributed)}`);
      if (reveal && r.truth !== null) facts.push(`True answer ${usd(r.truth)}`);
      const show = () => {
        tip.replaceChildren(el("b", {}, r.flow), ...facts.map((f) => el("div", {}, f)));
        tip.hidden = false;
        tip.style.left = `${Math.max(0, Math.min(x(r.caused) + 16, width - tip.offsetWidth))}px`;
        tip.style.top = `${top + row}px`;
      };
      const hide = () => { tip.hidden = true; };
      return el("g", {
        class: "row", tabindex: 0, role: "img", "aria-label": `${r.flow}. ${facts.join(". ")}`,
        onmouseenter: show, onmouseleave: hide, onfocus: show, onblur: hide,
      },
        el("rect", { class: "hit", x: 0, y: top + 2, width, height: row - 4, rx: 4 }),
        el("text", { x: 8, y: narrow ? top + 22 : y + 5 }, shorten(r.flow)),
        el("line", { class: "range", x1: x(r.low), x2: x(r.high), y1: y, y2: y }),
        el("circle", { class: "dot", cx: x(r.caused), cy: y, r: 7 }),
        r.attributed !== null ? el("rect", { class: "claim", x: x(r.attributed) - 7, y: y - 7, width: 14, height: 14 }) : null,
        reveal && r.truth !== null ? el("path", { class: "truth", d: diamond(x(r.truth), y) }) : null,
      );
    }),
  );
}

function axis(min, max, most) {
  const span = max - min || 1;
  const power = 10 ** Math.floor(Math.log10(span / most));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => span / s <= most);
  const first = Math.floor(min / step), last = Math.ceil(max / step);
  const ticks = Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
  return { ticks, low: ticks[0], high: ticks.at(-1) };
}

const shorten = (name) => (name.length > 31 ? `${name.slice(0, 30).trimEnd()}…` : name);
