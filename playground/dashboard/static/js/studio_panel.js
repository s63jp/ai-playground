// Studio read panel (dashboard Stage 1). Read-only: it only GETs the /api/studio/* views and renders
// them. Every value is written with textContent, so names and log entries from disk never become markup.

const el = (id) => document.getElementById(id);

async function getJson(path) {
  const r = await fetch(path, { headers: { accept: 'application/json' } });
  let body = null;
  try { body = await r.json(); } catch (_) { body = null; }
  if (!r.ok) {
    const detail = body && body.detail ? body.detail : `HTTP ${r.status}`;
    throw new Error(detail);
  }
  return body;
}

function fill(container, nodes) {
  container.replaceChildren(...nodes);
}

function line(text, cls) {
  const d = document.createElement('div');
  if (cls) d.className = cls;
  d.textContent = text;
  return d;
}

function table(headers, rows) {
  const t = document.createElement('table');
  const head = document.createElement('tr');
  for (const h of headers) {
    const th = document.createElement('th');
    th.textContent = h;
    head.appendChild(th);
  }
  t.appendChild(head);
  for (const row of rows) {
    const tr = document.createElement('tr');
    for (const cell of row) {
      const td = document.createElement('td');
      td.textContent = cell == null ? '—' : String(cell);
      tr.appendChild(td);
    }
    t.appendChild(tr);
  }
  return t;
}

async function loadSafety() {
  try {
    const s = await getJson('/api/studio/safety');
    fill(el('studio-safety'), [
      line(`S1 launch authorised: ${s.m7_s1_launch_authorised ? 'YES' : 'no'}`),
      line(s.launch_block_reason ? `Blocked: ${s.launch_block_reason}` : 'Launch not blocked by the gate.', 'muted small'),
    ]);
  } catch (e) {
    fill(el('studio-safety'), [line(`Launch gate unavailable: ${e.message}`, 'error')]);
  }
}

async function loadLadder() {
  try {
    const c = await getJson('/api/studio/curriculum');
    fill(el('studio-ladder'), [table(
      ['#', 'Stage', 'Status', 'Gate', 'Blocker / reason'],
      c.stages.map((s) => [s.order, s.name, s.status, s.gate || 'none', s.blocker || s.reason || '']),
    )]);
    if (c.phase_b) {
      const pb = c.phase_b;
      const ready = pb.pb0_readiness.items.filter((i) => i.status === 'ready').length;
      el('studio-ladder').append(
        line(`Phase B (${pb.ladder}). PB0 measurement readiness: ${ready}/${pb.pb0_readiness.items.length} criteria ready.`, 'muted small'),
        line(pb.note, 'muted small'),
        table(
          ['Gate', 'Stage', 'Status', 'Prerequisites', 'Blocked until'],
          pb.gates.map((g) => [g.gate_id + (g.terminal ? ' (terminal)' : ''), g.stage,
            g.reserved ? 'reserved' : g.ui_text, g.prerequisites.join(', ') || '-',
            g.blocked_until.join(', ') || '-']),
        ),
      );
    }
  } catch (e) {
    fill(el('studio-ladder'), [line(`Ladder unavailable: ${e.message}`, 'error')]);
  }
}

async function loadBrains() {
  try {
    const b = await getJson('/api/studio/brains');
    if (!b.brains.length) {
      fill(el('studio-brains'), [line('No registered brains yet.', 'muted small')]);
      return;
    }
    fill(el('studio-brains'), [table(
      ['Brain', 'Type', 'Status', 'UID'],
      b.brains.map((x) => [x.brain_id, x.brain_type, x.status, x.brain_uid]),
    )]);
  } catch (e) {
    fill(el('studio-brains'), [line(`Registry unavailable: ${e.message}`, 'error')]);
  }
}

async function loadGateLog(run) {
  const out = el('studio-gates');
  if (!run) { fill(out, [line('Enter a run folder name.', 'muted small')]); return; }
  try {
    const g = await getJson(`/api/studio/gates/${encodeURIComponent(run)}`);
    if (!g.entries.length) { fill(out, [line('The gate log is empty.', 'muted small')]); return; }
    fill(out, [table(
      ['Kind', 'Stage', 'Passed', 'Training steps'],
      g.entries.map((e) => [e.kind || 'stage', e.stage_id, e.passed ? 'yes' : 'no', e.training_steps]),
    )]);
  } catch (e) {
    fill(out, [line(`Gate log: ${e.message}`, 'error')]);
  }
}

export function initStudioPanel() {
  if (!el('studio-card')) return;
  el('studio-run-go').addEventListener('click', () => loadGateLog(el('studio-run').value.trim()));
  loadSafety();
  loadLadder();
  loadBrains();
}

initStudioPanel();
