// The same stock simulation as pipeline/scenarios.py (tests/test_site.py compares the two).
const RUN_OUT_SHARE = 0.5, OVERSTOCK_COVER = 8, WASTE_SHARE = 0.1;
function quantile(values, q) {
  const s = Float64Array.from(values).sort(), p = (s.length - 1) * q, i = Math.floor(p);
  return s[i] + (p - i) * ((s[i + 1] ?? s[i]) - s[i]);
}
function simulate(demand, stock, usual, pace, lead, life) {
  const ages = life == null ? 1 : life + 1;
  const level = [], lost = [], waste = [];
  for (const path of demand) {
    const b = new Array(ages).fill(0), L = [], M = [], W = [];
    b[Math.min(1, ages - 1)] = stock;
    path.forEach((d, t) => {
      b[0] += t < lead ? usual : usual * pace;
      let need = d;
      for (let a = ages - 1; a >= 0; a--) { const sold = Math.min(b[a], need); b[a] -= sold; need -= sold; }
      M.push(need);
      if (life != null) { W.push(b[ages - 1]); for (let a = ages - 1; a > 0; a--) b[a] = b[a - 1]; b[0] = 0; } else W.push(0);
      L.push(b.reduce((x, y) => x + y, 0));
    });
    level.push(L); lost.push(M); waste.push(W);
  }
  return { level, lost, waste };
}
function verdict(sim, demand) {
  const n = demand.length, H = demand[0].length, sum = (m) => m.reduce((s, r) => s + r.reduce((x, y) => x + y, 0), 0);
  const byWeek = new Array(H).fill(0);
  sim.lost.forEach((r) => { const f = r.findIndex((x) => x > 0); if (f >= 0) for (let t = f; t < H; t++) byWeek[t] += 1 / n; });
  const week = (p) => { const i = byWeek.findIndex((x) => x >= p - 1e-9); return i < 0 ? null : i + 1; };
  const total = sum(demand), lost = sum(sim.lost), waste = sum(sim.waste), end = sim.level.map((r) => r[H - 1]);
  const wasteShare = waste / Math.max(total - lost + waste + end.reduce((x, y) => x + y, 0), 1e-9);
  const cover = quantile(end, 0.5) / Math.max(total / n / H, 1e-9), p = byWeek[H - 1];
  return {
    outcome: p >= RUN_OUT_SHARE - 1e-9 ? "runs out" : cover > OVERSTOCK_COVER || wasteShare > WASTE_SHARE ? "overstock" : "balanced",
    p_run_out: p, run_out_week: week(RUN_OUT_SHARE), risk_week: week(0.1), lost_share: lost / Math.max(total, 1e-9),
    waste_share: wasteShare, end_cover_weeks: cover, lost_units: lost / n, waste_units: waste / n,
  };
}
if (typeof module !== "undefined") module.exports = { simulate, verdict, quantile };
