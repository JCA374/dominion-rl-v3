// Overview page: the "Now" box, the one head-to-head chart, the decision timeline and the podcast list.
// Status comes from the shared 'status' event (common.js); the chart and the podcast list fetch their own small
// data files directly, since status.json does not carry them.
let DEADLINE = null;
function timeLeftText() {
  if (!DEADLINE) return '–';
  const sec = Math.max(0, (DEADLINE - new Date()) / 1000);
  if (!sec) return 'reached';
  const d = Math.floor(sec / 86400), h = Math.floor(sec % 86400 / 3600), m = Math.floor(sec % 3600 / 60);
  return (d ? d + ' d ' : '') + h + ' h ' + m + ' min';
}

function finalHtml(f) {
  // the push's one sealed promotion test, shown above the live cards once it exists
  return `<div class="box" style="margin-bottom:1rem"><h3>Result: ${f.promoted ? 'a new best network' : 'c2 stays the best'}</h3>
    <p>The final pick (c3c, iteration ${esc(String(f.iter))}) scored <b>${pct(f.score)}</b> against c2 on
    ${Number(f.games).toLocaleString()} sealed games (95% ${pct(f.ci95[0])}&ndash;${pct(f.ci95[1])}).
    ${f.promoted ? 'It also held its level against every older opponent, so it is promoted.' : ''}</p></div>`;
}

function renderNow(st, h2h) {
  if (!st) { $('now').innerHTML = '<p class="muted">No data yet.</p>'; return; }
  if (h2h && h2h.final) { $('now').innerHTML = finalHtml(h2h.final); return; }
  const C = st.config || {}, runs = st.runs || [];
  DEADLINE = C.deadline ? new Date(C.deadline) : null;
  const alive = runs.filter((r) => r.alive);
  const run = alive[0] || runs[runs.length - 1] || null;
  const iterText = run && run.last && run.last.iter != null ? Number(run.last.iter).toLocaleString() : '–';

  const pts = (h2h && h2h.points) || [];
  const aliveRun = alive[0] || null;
  // newest check for the alive run; if there is no alive run, fall back to the newest check overall; if the alive
  // run has no checks yet, say so rather than showing an older run's number.
  const pool = aliveRun ? pts.filter((p) => p.run === aliveRun.run) : pts;
  const latest = pool.length ? pool[pool.length - 1] : null;
  let checkCard;
  if (latest) {
    const [lo, hi] = latest.ci95 || [latest.score, latest.score];
    const verdict = lo > 0.5 ? 'Ahead' : hi < 0.5 ? 'Behind' : 'Too close to call';
    checkCard = { k: 'Latest check vs c2', v: pct(latest.score),
      s: `${esc(latest.run)} iteration ${latest.iter} · ${latest.games} games · 95% ${pct(lo)}–${pct(hi)} · ${verdict}` };
  } else {
    checkCard = { k: 'Latest check vs c2', v: '–', s: 'Awaiting first check' };
  }

  const timeCard = { k: 'Time left', v: timeLeftText(), s: C.deadline_text ? 'until ' + C.deadline_text : '', id: 'timeleft' };
  if (!DEADLINE) { timeCard.v = 'Training window ended'; }

  const runLine = run ? `${esc(run.run)} · iteration ${esc(iterText)} · ${run.alive ? 'training now' : 'stopped'}` : '–';

  $('now').innerHTML = `<div class="card"><div class="k">${esc(checkCard.k)}</div><div class="v">${checkCard.v}</div><div class="s">${checkCard.s}</div></div>` +
    `<div class="card"><div class="k">${esc(timeCard.k)}</div><div class="v" id="${timeCard.id}">${esc(timeCard.v)}</div><div class="s">${esc(timeCard.s)}</div></div>` +
    `<p class="muted small">${runLine}</p>`;
  setInterval(() => {
    const el = $('timeleft');
    if (el && DEADLINE) el.textContent = timeLeftText();
  }, 30000);
}

function renderChart(h2h, st) {
  const pts = (h2h && h2h.points) || [];
  const box = $('chart') && $('chart').closest('.chartbox');
  if (!pts.length) { if (box) box.innerHTML = '<p class="muted">Not measured yet.</p>'; return; }
  const goal = st && st.config && st.config.goal && st.config.goal.target;
  h2hChart($('chart'), pts, { goal });
}

function timelineHtml(decisions) {
  const dec = decisions.slice(0, 3);
  if (!dec.length) return '<p class="muted">No decisions logged yet.</p>';
  return dec.map((d) => `<details><summary><b>${esc(d.title)}</b> <span class="muted small">${esc((d.t || '').replace('T', ' ').slice(0, 16))}</span></summary>` +
    `<p>${esc(d.text)}</p>${d.rejected ? `<p class="muted"><b>Rejected:</b> ${esc(d.rejected)}</p>` : ''}</details>`).join('') +
    '<p class="muted small"><a href="log.html">All updates in the Log</a></p>';
}

function renderListen(d) {
  const el = $('listen');
  if (!d || !d.episodes || !d.episodes.length) { el.innerHTML = '<p class="muted">No episodes yet.</p>'; return; }
  const eps = d.episodes, newest = eps[0], src = (newest.mp3 || '').replace(/^\.\.\//, '');
  el.innerHTML = `<div class="box">
      <h3>${esc(newest.title)}</h3>
      <p class="muted small">${esc(newest.date)} · ${esc(newest.minutes)} min</p>
      <audio controls preload="metadata" style="width:100%" src="${esc(src)}"></audio>
    </div>
    <ul>${eps.slice(1).map((e) => `<li><a href="podcast/index.html">${esc(e.title)}</a> <span class="muted small">${esc(e.date)}</span></li>`).join('')}</ul>
    <p class="muted small">All episodes, with notes and transcripts, on the <a href="podcast/index.html">Podcast</a> tab.</p>`;
}

Promise.all([
  window.STATUS ? Promise.resolve(window.STATUS)       // common.js may have fired 'status' before this script ran
    : new Promise((resolve) => document.addEventListener('status', (ev) => resolve(ev.detail), { once: true })),
  get('h2h.json'),
  get('podcast.json'),
]).then(([st, h2h, podcast]) => {
  renderNow(st, h2h);
  renderChart(h2h, st);
  $('timeline').innerHTML = timelineHtml((st && st.decisions) || []);
  renderListen(podcast);
});
