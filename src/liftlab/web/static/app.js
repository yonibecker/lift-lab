import { effectChart } from "./chart.js";
import { el, usd } from "./dom.js";

const VERDICTS = {
  KEEP: ["✓", "Keep"],
  STOP: ["✕", "Stop"],
  KEEP_TESTING: ["…", "Keep testing"],
  NO_CLEAR_EFFECT: ["–", "No clear effect"],
  BROKEN_SPLIT: ["!", "Check the split"],
  WAITING: ["…", "Collecting data"],
};
const $ = (selector) => document.querySelector(selector);

async function api(path, body) {
  const response = await fetch(`/api/${path}`, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Lift-Lab": "1" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Lift Lab couldn't do that. Try again.");
  }
  return data;
}

/** Shows progress, then the result or a readable error. Ignores answers that arrive out of date. */
const latest = new WeakMap();
async function fill(target, waiting, load, render) {
  const turn = Symbol();
  latest.set(target, turn);
  if (target.childElementCount) target.classList.add("busy");
  else target.replaceChildren(el("p", { class: "loading" }, waiting));
  let content;
  try {
    content = render(await load());
  } catch (error) {
    content = [message(error.message, "error")];
  }
  if (latest.get(target) !== turn) return;
  target.classList.remove("busy");
  target.replaceChildren(...content);
}

const message = (text, kind = "", ...more) =>
  el("div", { class: `message ${kind}` }, el("p", {}, text), ...more.map((m) => el("p", {}, m)));

function verdict(code) {
  const [icon, label] = VERDICTS[code];
  return el("span", { class: "verdict" }, el("span", { class: `icon ${code}`, "aria-hidden": "true" }, icon), label);
}

const figure = (label, value, note) =>
  el("div", {}, el("dt", {}, label), el("dd", {}, el("div", { class: "value" }, value), note ? el("small", {}, note) : null));

function table(headings, rows) {
  const cell = (tag, content, i) => el(tag, {
    class: headings[i].startsWith("#") ? "num" : null,
    "data-label": tag === "td" && i ? headings[i].replace("#", "") : null, // shown on phones
  }, content);
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, headings.map((h, i) => cell("th", h.replace("#", ""), i)))),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((c, i) => cell("td", c, i)))))));
}

// ---------- Demo store ----------
let demo = null;
function renderDemo(report) {
  demo = report;
  const reveal = $("#demo-controls").reveal.checked;
  const order = Object.keys(VERDICTS);
  const ranked = report.results.toSorted((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict));
  const sum = (key) => report.results.reduce((total, r) => total + r[key], 0);
  const headings = ["Flow", "#Attribution claims", "#Really caused", "#Low", "#High", ...(reveal ? ["#True answer"] : [])];
  return [
    el("dl", { class: "figures" },
      figure("Sales attribution claims", usd(sum("attributed"))),
      figure("Sales these flows really caused", usd(report.caused), `Likely ${usd(report.low)} to ${usd(report.high)}`),
      figure("Cost of testing", `${usd(sum("holdout_cost_per_week"))} a week`, "Estimated sales lost by holding shoppers out")),
    effectChart(report.results, { reveal }),
    el("h2", {}, "What to do"),
    table(["Flow", "Verdict", "Why"], ranked.map((r) => [el("strong", {}, r.flow), verdict(r.verdict), r.advice])),
    el("details", {}, el("summary", {}, "See the numbers"),
      table(headings, report.results.map((r) =>
        [r.flow, usd(r.attributed), usd(r.caused), usd(r.low), usd(r.high), ...(reveal ? [usd(r.truth)] : [])]))),
  ];
}

function loadDemo() {
  const form = $("#demo-controls");
  return fill($("#demo-output"), "Analyzing the store. The first time takes about 20 seconds...",
    () => api(`demo?weeks=${form.weeks.value}&holdout=${form.holdout.value}`), renderDemo);
}

// ---------- Your tests ----------
const klaviyoLink = (id, text) =>
  el("a", { href: `https://www.klaviyo.com/flow/${encodeURIComponent(id)}/edit`, target: "_blank", rel: "noopener" }, text);

function explain(test) {
  if (test.result) return test.result.advice;
  if (!test.first_result) return test.status === "live" ? "Waiting for the first shopper." : "Turn this flow on in Klaviyo to start.";
  const date = new Date(test.first_result);
  const day = date.toLocaleDateString(undefined, { month: "long", day: "numeric" });
  return date > new Date() ? `First results on ${day}.` : "Needs finished shoppers in both groups.";
}

function renderTests(tests) {
  const measured = tests.filter((t) => t.result);
  $("#save-labels").disabled = measured.length === 0;
  if (!tests.length) return [message("No tests yet. Start one below.")];
  const range = (t) => t.result
    ? [usd(t.result.caused), el("small", {}, `${usd(t.result.low)} to ${usd(t.result.high)}`)] : "–";
  const status = (t) => t.status.charAt(0).toUpperCase() + t.status.slice(1);
  return [
    measured.length ? effectChart(measured.map((t) => ({ ...t.result, flow: t.name }))) : null,
    table(["Test", "#Got it", "#Held out", "#Measured", "#Really caused", "Verdict"], tests.map((t) => [
      [klaviyoLink(t.id, t.name), el("small", {}, `${status(t)}, ${t.holdout_percent}% held out`)],
      t.treatment.toLocaleString(), t.control.toLocaleString(), t.measured.toLocaleString(), range(t),
      [verdict(t.result?.verdict ?? "WAITING"), el("small", {}, explain(t))],
    ])),
  ].filter(Boolean);
}

const loadTests = () => {
  $("#save-labels").disabled = true;
  $("#label-status").textContent = "";
  return fill($("#tests-output"), "Reading your tests from Klaviyo...",
    () => api(`tests?window_days=${$("#test-controls").window.value}`), renderTests);
};

async function loadFlows() {
  const form = $("#new-test"), button = form.querySelector("button");
  try {
    const flows = await api("flows");
    form.flow.replaceChildren(...(flows.length
      ? flows.map((f) => el("option", { value: f.id, disabled: f.blocked_by.length ? "" : null },
          `${f.name} (${f.blocked_by.length ? `can't copy: ${f.blocked_by.join(", ")}` : f.status})`))
      : [el("option", {}, "No flows with steps in this account")]));
    form.flow.disabled = button.disabled = !flows.some((f) => !f.blocked_by.length);
  } catch {
    form.flow.replaceChildren(el("option", {}, "Connect Klaviyo first"));
  }
}

/** Disables a button while its action runs, so a double click can't create two flows. */
async function busy(button, action) {
  button.disabled = true;
  try { await action(); } finally { button.disabled = false; }
}

$("#demo-controls").addEventListener("change", (event) => {
  if (event.target.name === "reveal" && demo) $("#demo-output").replaceChildren(...renderDemo(demo));
  else loadDemo();
});
$("#test-controls").addEventListener("change", loadTests);
$("#refresh").addEventListener("click", (event) => busy(event.target, async () => {
  await api("refresh", {}).catch(() => {});
  await Promise.all([loadTests(), loadFlows()]);
}));
$("#save-labels").addEventListener("click", (event) => busy(event.target, async () => {
  const status = $("#label-status");
  status.textContent = "Saving...";
  try {
    const { saved } = await api("labels", { window_days: Number($("#test-controls").window.value) });
    status.textContent = `Saved as tags on ${saved.length} ${saved.length === 1 ? "flow" : "flows"}.`;
  } catch (error) {
    status.textContent = `Not saved. ${error.message}`;
  }
}));
$("#new-test").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.target, output = $("#new-test-output");
  busy(form.querySelector("button"), async () => {
    output.replaceChildren(el("p", { class: "note" }, "Creating the draft in Klaviyo..."));
    try {
      const { id } = await api("tests", { flow_id: form.flow.value, holdout_percent: Number(form.percent.value) });
      output.replaceChildren(message("Draft created.", "",
        el("span", {}, klaviyoLink(id, "Review it in Klaviyo"), ", then turn it on and turn the original flow off. Otherwise shoppers get both.")));
      loadTests();
    } catch (error) {
      output.replaceChildren(message(error.message, "error"));
    }
  });
});

// ---------- Pages ----------
const loaders = { demo: loadDemo, tests: () => Promise.all([loadTests(), loadFlows()]), how: () => {} };
const opened = new Set();
function route() {
  const page = location.hash.slice(1) in loaders ? location.hash.slice(1) : "demo";
  for (const name of Object.keys(loaders)) $(`#page-${name}`).hidden = name !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${page}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (!opened.has(page)) { opened.add(page); loaders[page](); }
}
addEventListener("hashchange", route);
route();
