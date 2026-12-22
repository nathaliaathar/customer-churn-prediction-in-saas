// Title: RevenueIQ static showcase interactions
// Explanation: Render validated precomputed results as dependency-free SVG charts and controls.
(function () {
  "use strict";

  const D = window.REVENUEIQ_DATA;
  const CFG = window.REVENUEIQ_CONFIG || {};
  if (!D) return;

  const COLORS = {
    highest_incremental_profit: "#3559d8",
    highest_revenue_at_risk: "#7564ec",
    highest_churn_probability: "#c9862b",
    baseline: "#c15858",
  };
  const SHORT = {
    highest_incremental_profit: "Profit-based",
    highest_revenue_at_risk: "Revenue-based",
    highest_churn_probability: "Risk-based",
  };
  const SVGNS = "http://www.w3.org/2000/svg";

  // Title: Number formatters
  // Explanation: Consistent currency, percent, and multiple formatting across the page.
  const fmt = {
    int: (v) => Math.round(v).toLocaleString("en-US"),
    usd: (v) => (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
    usd0: (v) => (v < 0 ? "-$" : "$") + Math.round(Math.abs(v)).toLocaleString("en-US"),
    usdk: (v) => (v < 0 ? "-$" : "$") + (Math.abs(v) / 1000).toFixed(1) + "K",
    usdm: (v) => "$" + (v / 1e6).toFixed(2) + "M",
    pct0: (v) => Math.round(v * 100) + "%",
    pct1: (v) => (v * 100).toFixed(1) + "%",
    pct2: (v) => (v * 100).toFixed(2) + "%",
    dec3: (v) => Number(v).toFixed(3),
    dec4: (v) => Number(v).toFixed(4),
    x: (v) => Number(v).toFixed(2) + "×",
  };
  const axisUsd = (v) => (Math.abs(v) >= 1000 ? (v < 0 ? "-$" : "$") + Math.round(Math.abs(v) / 1000) + "K" : fmt.usd0(v));
  const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVGNS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (parent) parent.appendChild(node);
    return node;
  }
  function text(parent, x, y, str, cls, anchor) {
    const t = el("text", { x, y, class: cls || "ax", "text-anchor": anchor || "start" }, parent);
    t.textContent = str;
    return t;
  }
  function svg(container, w, h) {
    container.innerHTML = "";
    return el("svg", { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet" }, container);
  }

  // Title: Bind data-driven text
  // Explanation: Every number in prose comes from showcase.js, never hand-typed.
  document.querySelectorAll("[data-bind]").forEach((node) => {
    const v = get(D, node.dataset.bind);
    if (v != null) node.textContent = (fmt[node.dataset.fmt] || String)(v);
  });
  const ci = D.model.test_ap_ci;
  document.getElementById("ap-ci").textContent = `${fmt.dec3(ci[0])}–${fmt.dec3(ci[1])}`;
  document.getElementById("lift-top1").textContent = fmt.x(D.model.lift[0].lift).replace(".00", "");

  // Title: Links and video configuration
  // Explanation: Show a clear pending state until the live app URL is configured.
  document.querySelectorAll(".js-repo-link").forEach((a) => (a.href = CFG.repoUrl || "#"));
  document.querySelectorAll(".js-live-link").forEach((a) => {
    if (CFG.liveAppUrl) {
      a.href = CFG.liveAppUrl;
    } else {
      a.href = CFG.repoUrl ? CFG.repoUrl + "#free-streamlit-community-cloud-deployment" : "#";
      a.title = "Live deployment link coming soon — opens setup instructions";
    }
  });
  const status = document.getElementById("live-status");
  status.textContent = CFG.liveAppUrl
    ? "Hosted free on Streamlit Community Cloud. The first load may take ~30 seconds while the app wakes up."
    : "Live link coming soon. The button opens the deployment instructions in the repository.";
  if (CFG.demoVideoUrl) {
    const slot = document.getElementById("video-slot");
    slot.innerHTML = /\.(mp4|webm)$/i.test(CFG.demoVideoUrl)
      ? `<video controls preload="metadata" src="${CFG.demoVideoUrl}"></video>`
      : `<iframe src="${CFG.demoVideoUrl}" title="RevenueIQ demo video" allow="accelerometer; encrypted-media; picture-in-picture" allowfullscreen loading="lazy"></iframe>`;
  }

  // Title: Horizontal bar chart helper
  // Explanation: Supports negative values, error whiskers, and per-row colors.
  function hbars(container, rows, opts) {
    const o = Object.assign({ rowH: 34, labelW: 190, valueW: 90, fmt: fmt.usd0 }, opts);
    o.w = Math.max(300, container.clientWidth || 640);
    if (o.w < 520) o.labelW = Math.min(o.labelW, 150);
    const h = rows.length * o.rowH + 12;
    const s = svg(container, o.w, h);
    const vals = rows.flatMap((r) => [r.value + (r.err || 0), r.value - (r.err || 0), 0]);
    const min = Math.min(...vals), max = Math.max(...vals);
    const x0 = o.labelW, x1 = o.w - o.valueW;
    const sx = (v) => x0 + ((v - min) / (max - min || 1)) * (x1 - x0);
    if (min < 0) el("line", { x1: sx(0), x2: sx(0), y1: 0, y2: h - 6, class: "ax-line", "stroke-width": 1.5 }, s);
    rows.forEach((r, i) => {
      const y = i * o.rowH + 6;
      text(s, 0, y + o.rowH / 2 + 4, r.label, "lbl");
      const a = sx(Math.min(0, r.value)), b = sx(Math.max(0, r.value));
      el("rect", { x: x0, y: y + 7, width: x1 - x0, height: o.rowH - 16, rx: 5, fill: "#eef1f6" }, s);
      el("rect", { x: a, y: y + 7, width: Math.max(2, b - a), height: o.rowH - 16, rx: 5, fill: r.color }, s);
      if (r.err) {
        const ya = y + o.rowH / 2;
        el("line", { x1: sx(r.value - r.err), x2: sx(r.value + r.err), y1: ya, y2: ya, stroke: "#19243b", "stroke-width": 1.4 }, s);
        [r.value - r.err, r.value + r.err].forEach((v) => el("line", { x1: sx(v), x2: sx(v), y1: ya - 5, y2: ya + 5, stroke: "#19243b", "stroke-width": 1.4 }, s));
      }
      text(s, o.w, y + o.rowH / 2 + 4, o.fmt(r.value), "val", "end");
    });
  }

  // Title: Predictive vs. revenue-only comparison
  // Explanation: Toggle between $0 email margin and $20 paid-offer profit views.
  const base = D.ml_vs_most_expensive.most_expensive_no_ml;
  const ml = D.ml_vs_most_expensive.ml_profit_gated;
  const lift = D.ml_vs_most_expensive.ml_lift_over_expensive_heuristic;

  function stat(dt, dd, cls) {
    return `<div><dt>${dt}</dt><dd class="${cls || ""}">${dd}</dd></div>`;
  }
  function renderVersus(mode) {
    const paid = mode === "paid";
    const card = (s, isMl) => {
      const outcome = paid ? s.paid_offer_expected_profit : s.expected_retained_margin_zero_cost_email;
      return [
        stat("Avg churn propensity", fmt.pct2(s.avg_churn_probability)),
        stat("Expected churners reached", s.expected_churners.toFixed(1)),
        stat("Expected retained revenue", fmt.usd0(s.expected_retained_revenue)),
        stat(paid ? "Expected profit after $20 offers" : "Retained margin (no offer cost)", fmt.usd0(outcome), outcome < 0 ? "neg" : "pos"),
        stat("Avg monthly bill", fmt.usd(s.avg_monthly_charges)),
        stat("Offers with negative expected value", fmt.int(isMl ? 0 : s.negative_profit_customers), isMl ? "pos" : "neg"),
      ].join("");
    };
    document.getElementById("vs-ml").innerHTML = card(ml, true);
    document.getElementById("vs-base").innerHTML = card(base, false);

    const metricKey = paid ? "paid_offer_expected_profit" : "expected_retained_margin_zero_cost_email";
    document.getElementById("vs-chart-title").textContent = paid ? "Expected profit after $20 offers (500 customers)" : "Expected retained revenue and margin (500 customers, $0 email)";
    const rows = paid
      ? [
          { label: "Predictive (RevenueIQ)", value: ml[metricKey], color: COLORS.highest_incremental_profit },
          { label: "Top-500 billing (no ML)", value: base[metricKey], color: COLORS.baseline },
        ]
      : [
          { label: "Predictive · retained revenue", value: ml.expected_retained_revenue, color: COLORS.highest_incremental_profit },
          { label: "No ML · retained revenue", value: base.expected_retained_revenue, color: COLORS.baseline },
          { label: "Predictive · retained margin", value: ml[metricKey], color: "#8aa0ee" },
          { label: "No ML · retained margin", value: base[metricKey], color: "#e3a3a3" },
        ];
    hbars(document.getElementById("vs-chart"), rows, { labelW: 220 });
    document.getElementById("vs-note").textContent = paid
      ? `Profit swing of ${fmt.usd0(lift.paid_offer_profit_gain)}: the billing-only list funds ${base.negative_profit_customers} offers whose expected value is below their $20 cost.`
      : `Even with free outreach, model ranking retains ${fmt.x(lift.retained_revenue_multiple_same_k)} more expected revenue (+${fmt.usd0(lift.retained_revenue_gain_same_k)}) from the same number of contacts.`;
  }
  document.querySelectorAll(".toggle-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll(".toggle-btn").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", b === btn);
      });
      vsMode = btn.dataset.mode;
      renderVersus(vsMode);
    })
  );
  let vsMode = "paid";
  renderVersus(vsMode);

  // Title: Budget frontier line chart with slider
  // Explanation: Precomputed engine outputs for each budget; slider snaps to computed points.
  const strategies = Object.keys(SHORT);
  const budgets = [...new Set(D.budget_frontier.map((r) => r.budget))].sort((a, b) => a - b);
  const byKey = {};
  D.budget_frontier.forEach((r) => (byKey[`${r.strategy}|${r.budget}`] = r));
  const posEvSpend = D.portfolio.positive_ev_customers * D.assumptions.offer_cost;

  document.getElementById("frontier-legend").innerHTML = strategies
    .map((s) => `<span><i style="background:${COLORS[s]}"></i>${SHORT[s]}</span>`)
    .join("");

  function renderFrontier(selected) {
    const box = document.getElementById("frontier-chart");
    const W = Math.max(300, box.clientWidth || 700), H = W < 500 ? 260 : 330, L = 52, R = 12, T = 14, B = 34;
    const s = svg(box, W, H);
    const profits = D.budget_frontier.map((r) => r.profit);
    const yMin = Math.min(...profits, 0), yMax = Math.max(...profits);
    const xMax = budgets[budgets.length - 1];
    const sx = (v) => L + (v / xMax) * (W - L - R);
    const sy = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);

    for (let i = 0; i <= 4; i++) {
      const v = yMin + ((yMax - yMin) * i) / 4;
      el("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "ax-line" }, s);
      text(s, L - 8, sy(v) + 4, axisUsd(v), "ax", "end");
    }
    el("line", { x1: L, x2: W - R, y1: sy(0), y2: sy(0), stroke: "#b9c2d3", "stroke-width": 1.2 }, s);
    [0, 10000, 20000, 30000, 40000, 50000].forEach((v) => text(s, sx(v), H - 10, axisUsd(v), "ax", "middle"));

    el("line", { x1: sx(posEvSpend), x2: sx(posEvSpend), y1: T, y2: H - B, stroke: "#14846d", "stroke-dasharray": "4 4", "stroke-width": 1.2 }, s);
    text(s, sx(posEvSpend) + 6, H - B - 8, `${fmt.int(D.portfolio.positive_ev_customers)} positive-EV customers`, "ax");

    strategies.slice().reverse().forEach((st) => {
      const pts = budgets.map((b) => `${sx(b)},${sy(byKey[`${st}|${b}`].profit)}`).join(" ");
      el("polyline", { points: pts, fill: "none", stroke: COLORS[st], "stroke-width": st === "highest_incremental_profit" ? 3.2 : 2.4, "stroke-linejoin": "round", "stroke-dasharray": st === "highest_revenue_at_risk" ? "7 5" : "" }, s);
    });
    el("line", { x1: sx(selected), x2: sx(selected), y1: T, y2: H - B, stroke: "#19243b", "stroke-width": 1, opacity: 0.35 }, s);
    strategies.forEach((st) => {
      const r = byKey[`${st}|${selected}`];
      el("circle", { cx: sx(selected), cy: sy(r.profit), r: 5.5, fill: "#fff", stroke: COLORS[st], "stroke-width": 2.6 }, s);
    });
  }

  function renderReadout(b) {
    document.getElementById("budget-out").textContent = fmt.usd0(b);
    const rows = strategies.map((st) => byKey[`${st}|${b}`]);
    document.getElementById("frontier-readout").innerHTML =
      `<h4>At a ${fmt.usd0(b)} budget</h4>` +
      rows
        .map(
          (r) => `<div class="ro-row"><span class="name"><i style="background:${COLORS[r.strategy]}"></i>${SHORT[r.strategy]}</span>
          <span class="count">${fmt.int(r.customers)} customers · ${fmt.usd0(r.retained_revenue)} retained</span>
          <span class="profit ${r.profit < 0 ? "neg" : "pos"}">${fmt.usd0(r.profit)}</span></div>`
        )
        .join("");

    const [pr, rv, rk] = rows;
    let msg;
    if (b === 0) {
      msg = "No budget, no offers. Move the slider to allocate spend.";
    } else if (b <= posEvSpend) {
      msg = `Profit- and revenue-based rankings select the same customers here (profit is a positive linear function of revenue at risk under uniform assumptions). Risk-only ranking earns ${fmt.usd0(pr.profit - rk.profit)} less because it targets low-bill accounts.`;
    } else {
      msg = `Above ${fmt.usd0(posEvSpend)} there are no more positive-EV customers. Profit-based targeting stops at ${fmt.int(pr.customers)} customers; revenue-based keeps spending and earns ${fmt.usd0(pr.profit - rv.profit)} less.`;
    }
    document.getElementById("frontier-insight").innerHTML = `<b class="title">Decision insight</b>${msg}`;
  }

  const slider = document.getElementById("budget");
  slider.max = budgets.length - 1;
  slider.value = Math.max(0, budgets.indexOf(10000));
  const onSlide = () => {
    const b = budgets[Number(slider.value)];
    renderFrontier(b);
    renderReadout(b);
  };
  slider.addEventListener("input", onSlide);
  onSlide();

  // Title: Effectiveness sensitivity bars
  // Explanation: Show downside if the offer works less than the assumed 40%.
  const costs = [...new Set(D.sensitivity.map((r) => r.offer_cost))];
  const sel = document.getElementById("sens-cost");
  sel.innerHTML = costs.map((c) => `<option value="${c}" ${c === D.assumptions.offer_cost ? "selected" : ""}>${fmt.usd0(c)}</option>`).join("");
  function renderSens() {
    const c = Number(sel.value);
    const rows = D.sensitivity
      .filter((r) => r.offer_cost === c)
      .map((r) => ({
        label: `${fmt.pct0(r.effectiveness)} effective · ${fmt.int(r.customers)} cust.`,
        value: r.profit,
        color: Math.abs(r.effectiveness - D.assumptions.intervention_effectiveness) < 1e-9 ? "#3559d8" : "#9fb1ef",
      }));
    hbars(document.getElementById("sens-chart"), rows, { labelW: 210 });
  }
  sel.addEventListener("change", renderSens);
  renderSens();

  // Title: Model comparison and SHAP charts
  // Explanation: Cross-validated PR-AUC with one-SD whiskers, plus global mean |SHAP| drivers.
  const MODEL_NAMES = {
    xgboost: "XGBoost",
    hist_gradient_boosting: "Hist. gradient boosting",
    logistic: "Logistic regression ✓",
    logistic_class_weight: "Logistic (balanced)",
    random_forest: "Random forest",
    lightgbm: "LightGBM",
    dummy_prior: "Dummy baseline",
  };
  function renderModelCharts() {
    hbars(
      document.getElementById("cv-chart"),
      D.model.cv_comparison.map((r) => ({
        label: MODEL_NAMES[r.model] || r.model,
        value: r.ap_mean,
        err: r.ap_std,
        color: r.model === D.model.selected ? "#3559d8" : r.model === "dummy_prior" ? "#d9dee8" : "#a9b5d8",
      })),
      { labelW: 170, valueW: 60, fmt: fmt.dec3 }
    );
    hbars(
      document.getElementById("shap-chart"),
      D.model.shap_drivers.map((r) => ({ label: r.label, value: r.mean_abs_shap, color: "#7564ec" })),
      { labelW: 230, valueW: 60, fmt: fmt.dec3 }
    );
  }
  renderModelCharts();

  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      renderVersus(vsMode);
      onSlide();
      renderSens();
      renderModelCharts();
    }, 150);
  });

  // Title: Product walkthrough tabs
  // Explanation: Describe each of the four Streamlit pages beside a real screenshot.
  const P = D.portfolio;
  const PAGES = [
    {
      img: "assets/screens/overview.jpg",
      title: "Executive Overview",
      body: "Portfolio health at a glance, filtered by plan.",
      bullets: [
        `${fmt.int(P.active_customers)} active customers, ${fmt.usdk(P.expected_revenue_at_risk)} expected revenue at risk`,
        "Revenue exposure by plan with data-driven focus recommendations",
        "Customers to review, with one-click drill-down into details",
        "Collapsible Model & Methodology transparency panel",
      ],
    },
    {
      img: "assets/screens/customer-explorer.jpg",
      title: "Customer Explorer",
      body: "Search all 100,000 accounts or filter by plan and risk tier.",
      bullets: [
        "Calibrated churn propensity and annualized revenue exposure",
        "Per-customer offer unit economics (expected profit, ROI)",
        "Exact linear SHAP drivers vs. active-base benchmarks",
        "State persists across pages within the session",
      ],
    },
    {
      img: "assets/screens/strategy-simulator.jpg",
      title: "Strategy Simulator",
      body: "Model the financial trade-offs of a retention campaign.",
      bullets: [
        "Profit-, revenue-, and risk-based targeting vs. a no-ML top-billing baseline",
        "Budget, offer cost, and assumed effectiveness controls",
        "Advanced mode with tier-level margins, costs, and effectiveness",
        "Budget frontier and effectiveness stress tests",
      ],
    },
    {
      img: "assets/screens/copilot.jpg",
      title: "Intelligent Analytics Copilot",
      body: "Ask business questions in plain English. Deterministic, offline, no API keys.",
      bullets: [
        "Intent classification, synonyms, and entity extraction route questions to 11 validated tools",
        "Follow-ups like “what about Enterprise?” reuse conversation context",
        "Executive recommendation, KPI cards, charts, and a full audit trail",
        "Every figure is computed by the model and financial engine; nothing is generated text",
      ],
    },
  ];
  function showTab(i) {
    const p = PAGES[i];
    document.querySelectorAll(".tab").forEach((t, j) => {
      t.classList.toggle("is-active", i === j);
      t.setAttribute("aria-selected", i === j);
    });
    document.getElementById("walk-copy").innerHTML = `<h3>${p.title}</h3><p>${p.body}</p><ul>${p.bullets.map((b) => `<li>${b}</li>`).join("")}</ul>`;
    const img = document.getElementById("walk-img");
    img.src = p.img;
    img.alt = `RevenueIQ ${p.title} page screenshot`;
    document.getElementById("walk-caption").textContent = `RevenueIQ · ${p.title}`;
  }
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showTab(Number(t.dataset.tab))));
  showTab(0);
})();
