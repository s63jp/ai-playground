/* M-B11: gated Phase B Start panel (Live neural training tab).
 *
 * Authorise → the owner types the run name; the server writes a single-use launch record (nothing starts).
 * Start     → the server launches the gated CLI route with that record (it is consumed before anything is created).
 * Stop      → terminates the run (no final checkpoint; every checkpoint and gate record stays).
 * Status is polled from /api/pb/status. All text is set with textContent (never innerHTML from server data).
 */
const $ = (id) => document.getElementById(id);
let recordPath = null;
let alive = false;

async function call(method, path, body) {
  const r = await fetch(path, {
    method, headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.ok === false) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
  return j;
}

function setError(msg) { $('pb-error').textContent = msg || ''; }

function fmt(v, d = 2) {
  if (v === null || v === undefined) return '—';
  return typeof v === 'number' ? (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(d)) : String(v);
}

function renderGates(gates) {
  const host = $('pb-gates');
  host.replaceChildren();
  if (!gates || !gates.length) {
    const s = document.createElement('span');
    s.className = 'muted small';
    s.textContent = 'No gate checks yet (the first check runs at the end of the 200 k stage budget).';
    host.appendChild(s);
    return;
  }
  const t = document.createElement('table');
  t.className = 'mono';
  t.style.cssText = 'width:100%;font-size:12px';
  const head = ['Steps', 'Gate', 'Status', 'Passed', 'Falls', 'M1 max (rad)', 'M6 median (rad)', 'Root median (m)',
                'Jerk median'];
  const tr = document.createElement('tr');
  for (const h of head) { const th = document.createElement('th'); th.textContent = h; th.style.textAlign = 'left'; tr.appendChild(th); }
  t.appendChild(tr);
  for (const g of gates) {
    const row = document.createElement('tr');
    const cells = [fmt(g.steps), g.gate_id || '—', g.status || '—', `${g.passed}/${g.episodes}`,
                   `${g.falls}/${g.episodes}`, fmt(g.m1_max), fmt(g.m6_median), fmt(g.root_median),
                   fmt(g.jerk_median, 0)];
    for (const c of cells) { const td = document.createElement('td'); td.textContent = c; row.appendChild(td); }
    if (g.status === 'dev_passed') row.style.color = 'var(--ok, #4ade80)';
    t.appendChild(row);
  }
  host.appendChild(t);
}

async function refresh() {
  try {
    const s = await call('GET', '/api/pb/status');
    alive = !!s.alive;
    const p = s.progress;
    let line;
    if (!s.run_name) line = 'No dashboard-launched Phase B run yet.';
    else if (alive) line = `TRAINING ${s.run_name}`;
    else line = `${s.run_name}: not running${s.returncode !== null && s.returncode !== undefined ? ` (exit ${s.returncode})` : ''}`;
    if (p) {
      line += ` · step ${fmt(p.total_valid_steps)} · stage ${p.stage} · σ ${fmt(p.sigma)}`
        + ` · falls ${fmt(p.roll_falls)}/${fmt(p.roll_episodes)} per rollout · ${fmt(p.steps_per_s, 0)} steps/s`;
    }
    $('pb-state').textContent = line;
    renderGates(s.gates);
    $('pb-log').textContent = (s.log_tail || []).join('\n');
  } catch (e) {
    $('pb-state').textContent = `status unavailable: ${e.message}`;
  }
  $('pb-stop').disabled = !alive;
  $('pb-start').disabled = alive || !recordPath;
  $('pb-authorise').disabled = alive;
}

$('pb-authorise').onclick = async () => {
  setError('');
  const name = $('pb-name').value.trim();
  const steps = Number($('pb-steps').value);
  const typed = prompt(`Authorise ONE Phase B training run?\n\nRun: ${name}\nLadder: m7_pb (ratified settings)\n`
    + `Step cap: ${steps.toLocaleString()}\n\nThis writes a single-use launch record valid for 48 hours. `
    + `Type the run name to confirm:`);
  if (typed === null) return;
  try {
    const j = await call('POST', '/api/pb/authorise', {
      run_name: name, confirm: typed, max_steps: steps, seed: Number($('pb-seed').value),
    });
    recordPath = j.record_path;
    $('pb-record').textContent = `Authorised: ${j.record.run_name} · record ${j.record.nonce.slice(0, 8)}… · `
      + `expires ${j.record.expires_at}. Press Start to launch it.`;
  } catch (e) { setError(e.message); }
  refresh();
};

$('pb-start').onclick = async () => {
  setError('');
  try {
    const j = await call('POST', '/api/pb/start', { record_path: recordPath, seed: Number($('pb-seed').value) });
    recordPath = null;
    $('pb-record').textContent = `Started ${j.run.run_name} (pid ${j.run.pid}). The record is consumed by the run.`;
  } catch (e) { setError(e.message); }
  refresh();
};

$('pb-stop').onclick = async () => {
  if (!confirm('Stop the Phase B run now? There will be no final checkpoint; every checkpoint and gate record stays.')) return;
  setError('');
  try { await call('POST', '/api/pb/stop'); } catch (e) { setError(e.message); }
  refresh();
};

refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 5000);
