// Line charts from stats.csv rows (Chart.js). cfg: {x, x_scale, x_label, y_label, y_max, series: [{key, label, style, color, scale}]}
// The y axis autoscales to the data; the box around the canvas has a fixed height (.chartbox .h) so it never grows.
function lineChart(canvas, rows, cfg, target, noteEl) {
  if (!window.Chart || !rows.length || !cfg.series || !cfg.series.length) return null;
  const X = (r) => +r[cfg.x || 'it'] * (cfg.x_scale || 1);
  const ds = cfg.series.map((s, i) => {
    const sc = s.scale ?? (cfg.percent === false ? 1 : 100);
    const pts = rows.filter((r) => r[s.key] !== '' && r[s.key] != null && !isNaN(r[s.key])).map((r) => ({ x: X(r), y: sc * r[s.key] }));
    const col = cssv(s.color || ['--accent', '--warn', '--good', '--bad', '--muted'][i % 5]);
    return { label: s.label || s.key, data: pts, borderColor: col, backgroundColor: col, showLine: s.style !== 'points', pointRadius: s.style === 'line' || !s.style ? 0 : 2.5, borderWidth: 1.5, tension: .2 };
  });
  const ys = ds.flatMap((d) => d.data.map((p) => p.y));
  if (!ys.length) return null;
  const pc = cfg.percent !== false;
  const yMin = cfg.y_min ?? (pc ? Math.max(0, Math.floor((Math.min(...ys) - 2) / 5) * 5) : undefined);
  const yMax = cfg.y_max ?? (pc ? Math.ceil((Math.max(...ys, target ? 100 * target : 0) + 1) / 2) * 2 : undefined);
  if (target && pc) ds.push({ label: `goal ${pct(target, 0)}`, data: [{ x: X(rows[0]), y: 100 * target }, { x: X(rows[rows.length - 1]), y: 100 * target }], borderColor: cssv('--bad'), borderDash: [5, 4], borderWidth: 1, pointRadius: 0 });
  if (noteEl) noteEl.textContent = `x axis: ${cfg.x_label || cfg.x || 'iteration'}.`;
  return new Chart(canvas, { type: 'line', data: { datasets: ds }, options: { animation: false, maintainAspectRatio: false,
    interaction: { mode: 'nearest', intersect: false },
    scales: { x: { type: 'linear', ticks: { color: cssv('--muted') }, grid: { color: cssv('--line') } },
      y: { min: yMin, max: yMax, title: { display: !!cfg.y_label, text: cfg.y_label || '', color: cssv('--muted') }, ticks: { color: cssv('--muted') }, grid: { color: cssv('--line') } } },
    plugins: { legend: { labels: { color: cssv('--ink'), boxWidth: 12 } } } } });
}
/** Rolling mean of rows[].key over the last `n` rows by index (not by time: iterations are not evenly spaced in
 *  wall time). Smooths noisy per-iteration evaluations (e.g. 100 games/iteration, +-5 points of luck). */
function rollingMean(rows, key, n) {
  const vals = rows.map((r) => (r[key] === '' || r[key] == null || isNaN(r[key])) ? null : +r[key]);
  const out = new Array(vals.length);
  for (let i = 0; i < vals.length; i++) {
    const win = vals.slice(Math.max(0, i - n + 1), i + 1).filter((v) => v != null);
    out[i] = win.length ? win.reduce((a, b) => a + b, 0) / win.length : null;
  }
  return out;
}
/** Compares the same stats.csv column across several runs on one chart: faint raw points per iteration plus a
 *  rolling-mean line, so two runs can be judged fairly even when they log at different iteration cadences.
 *  runs: [{label, color, rows}]. cfg: {x, x_label, y_label, percent, key, goal, smooth}. x should be a column that
 *  means the same thing for every run (e.g. "hours" = hours since THAT run's own start), not raw iteration count. */
function compareChart(canvas, runs, cfg) {
  if (!window.Chart) return null;
  const xk = cfg.x || 'hours', pc = cfg.percent !== false, sc = pc ? 100 : 1, win = cfg.smooth || 20;
  const ds = [];
  runs.forEach((run, i) => {
    const rows = (run.rows || []).filter((r) => r[cfg.key] !== '' && r[cfg.key] != null && !isNaN(r[cfg.key]) &&
      r[xk] !== '' && r[xk] != null && !isNaN(r[xk]));
    if (!rows.length) return;
    const col = cssv(run.color || ['--accent', '--good', '--warn', '--bad'][i % 4]);
    const raw = rows.map((r) => ({ x: +r[xk], y: sc * r[cfg.key] }));
    ds.push({ label: `${run.label} (raw)`, data: raw, borderColor: col, backgroundColor: col, showLine: false,
             pointRadius: 1.5, borderWidth: 0 });
    const sm = rollingMean(rows, cfg.key, win);
    const smooth = rows.map((r, j) => (sm[j] == null ? null : { x: +r[xk], y: sc * sm[j] })).filter((p) => p);
    ds.push({ label: `${run.label} (${win}-iter mean)`, data: smooth, borderColor: col, backgroundColor: col,
             showLine: true, pointRadius: 0, borderWidth: 2.5, tension: .15 });
  });
  if (!ds.length) return null;
  const ys = ds.flatMap((d) => d.data.map((p) => p.y));
  const xs = ds.flatMap((d) => d.data.map((p) => p.x));
  const yMin = pc ? Math.max(0, Math.floor((Math.min(...ys, cfg.goal ? 100 * cfg.goal : 100) - 3) / 5) * 5) : undefined;
  const yMax = pc ? Math.ceil((Math.max(...ys, cfg.goal ? 100 * cfg.goal : 0) + 2) / 2) * 2 : undefined;
  if (cfg.goal != null && pc && xs.length) {
    ds.push({ label: `goal ${pct(cfg.goal, 0)}`, data: [{ x: Math.min(...xs), y: 100 * cfg.goal }, { x: Math.max(...xs), y: 100 * cfg.goal }],
             borderColor: cssv('--bad'), borderDash: [5, 4], borderWidth: 1, pointRadius: 0 });
  }
  return new Chart(canvas, { type: 'line', data: { datasets: ds }, options: { animation: false, maintainAspectRatio: false,
    interaction: { mode: 'nearest', intersect: false },
    scales: { x: { type: 'linear', title: { display: !!cfg.x_label, text: cfg.x_label || '', color: cssv('--muted') },
                  ticks: { color: cssv('--muted') }, grid: { color: cssv('--line') } },
      y: { min: yMin, max: yMax, title: { display: !!cfg.y_label, text: cfg.y_label || '', color: cssv('--muted') }, ticks: { color: cssv('--muted') }, grid: { color: cssv('--line') } } },
    plugins: { legend: { labels: { color: cssv('--ink'), boxWidth: 12 } } } } });
}
