// Brain management panel (dashboard Stage 2). Every action is a POST or GET to /api/brains/* and every
// result or refusal is shown verbatim (rule and message from the server). All text is written with
// textContent, so names and manifest values from disk never become markup.

const $ = (id) => document.getElementById(id);

function errorText(data, status) {
  const d = data && data.detail;
  if (d && typeof d === 'object') return `${d.rule || 'refused'} (HTTP ${status}): ${d.message || ''}`;
  if (typeof d === 'string') return `HTTP ${status}: ${d}`;
  return `HTTP ${status}`;
}

async function call(method, path, { json, body, headers } = {}) {
  const init = { method, headers: { accept: 'application/json', ...(headers || {}) } };
  if (json !== undefined) {
    init.headers['content-type'] = 'application/json';
    init.body = JSON.stringify(json);
  } else if (body !== undefined) {
    init.body = body;
  }
  const r = await fetch(path, init);
  let data = null;
  try { data = await r.json(); } catch (_) { data = null; }
  return { ok: r.ok, status: r.status, data, error: r.ok ? null : errorText(data, r.status) };
}

function show(el, nodes) {
  el.replaceChildren(...nodes);
}

function text(t, cls) {
  const d = document.createElement('div');
  if (cls) d.className = cls;
  d.textContent = t;
  return d;
}

function table(headers, rows, onRow) {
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
    if (onRow) {
      tr.style.cursor = 'pointer';
      tr.addEventListener('click', () => onRow(row));
    }
    for (const cell of row.cells) {
      const td = document.createElement('td');
      td.textContent = cell == null ? '—' : String(cell);
      tr.appendChild(td);
    }
    t.appendChild(tr);
  }
  return t;
}

const state = { uid: null, brainId: null };

function setResult(el, res, okText) {
  if (res.error) show(el, [text(`Refused — ${res.error}`, 'error')]);
  else show(el, [text(okText(res.data))]);
}

async function loadList() {
  const q = $('brains-q').value.trim();
  const type = $('brains-type').value;
  const params = new URLSearchParams();
  if (q) params.set('q', q);
  if (type) params.set('type', type);
  const res = await call('GET', `/api/brains?${params}`);
  if (res.error) { show($('brains-list'), [text(`Registry unavailable — ${res.error}`, 'error')]); return; }
  $('brains-count').textContent = `(${res.data.count})`;
  if (!res.data.brains.length) { show($('brains-list'), [text('No brains match.', 'muted small')]); return; }
  show($('brains-list'), [table(
    ['Brain', 'Type', 'Status', 'UID'],
    res.data.brains.map((b) => ({ uid: b.brain_uid, cells: [b.brain_id, b.brain_type, b.status, b.brain_uid] })),
    (row) => selectBrain(row.uid),
  )]);
}

async function selectBrain(uid) {
  state.uid = uid;
  const detail = await call('GET', `/api/brains/${encodeURIComponent(uid)}`);
  if (detail.error) { show($('brains-detail'), [text(`Brain unavailable — ${detail.error}`, 'error')]); return; }
  const m = detail.data.manifest;
  state.brainId = m.brain_id;
  $('brains-detail-note').textContent = `${m.brain_id} · ${m.brain_type} · ${detail.data.record.status}`;
  show($('brains-detail'), [
    text(`UID ${uid}`), text(`Identity ${m.identity_sha256}`), text(`Contract ${m.contract_sha256}`),
    text(`Artefact ${m.artefact && m.artefact.path} (sha ${m.artefact && m.artefact.file_sha256})`),
    text(`Training run ${(m.training || {}).training_run_id || '—'}`),
    text(`Architecture ${JSON.stringify(m.architecture || {})}`, 'small'),
  ]);
  $('brains-actions').hidden = false;
  $('brains-confirm').value = '';
  $('brains-run-resume').disabled = true;
  $('brains-run-fork').disabled = true;
  await loadLineage(uid);
  await loadHistory(uid);
  await loadProfiles(uid);
  await loadEvaluations(uid);
  await loadRetention(uid);
}

async function loadLineage(uid) {
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/lineage`);
  if (res.error) { show($('brains-lineage'), [text(res.error, 'error')]); return; }
  const lines = [];
  lines.push(text(`Ancestors: ${res.data.ancestors.length ? res.data.ancestors.map((a) => `${a.brain_id} (${a.brain_uid})`).join(' ← ') : 'none (root brain)'}`));
  lines.push(text(`Children: ${res.data.children.length ? res.data.children.map((c) => `${c.brain_id} (${c.brain_uid})`).join(', ') : 'none'}`));
  show($('brains-lineage'), lines);
}

async function loadHistory(uid) {
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/history`);
  if (res.error) { show($('brains-history'), [text(res.error, 'error')]); return; }
  if (!res.data.history.length) { show($('brains-history'), [text('No checkpoint history recorded.', 'muted small')]); return; }
  show($('brains-history'), [table(
    Object.keys(res.data.history[0]),
    res.data.history.map((h) => ({ cells: Object.values(h).map((v) => (typeof v === 'object' ? JSON.stringify(v) : v)) })),
  )]);
}

async function loadProfiles(uid) {
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/profiles`);
  if (res.error) { show($('brains-profiles'), [text(res.error, 'error')]); return; }
  if (!res.data.profiles.length) { show($('brains-profiles'), [text('No compatibility profiles declared at registration.', 'muted small')]); return; }
  show($('brains-profiles'), res.data.profiles.map((p) => text(JSON.stringify(p), 'small')));
}

function requireSelected() {
  if (!state.uid) throw new Error('select a brain first');
  return state.uid;
}

async function onLoad() {
  try {
    const uid = requireSelected();
    const res = await call('POST', `/api/brains/${encodeURIComponent(uid)}/load`);
    setResult($('brains-action-result'), res, (d) => `Loaded and verified: ${d.contract_check} check, status ${d.status}. No weights were returned.`);
  } catch (e) { show($('brains-action-result'), [text(e.message, 'error')]); }
}

async function onExport() {
  try {
    const uid = requireSelected();
    const resumable = $('brains-resumable').checked;
    const res = await call('POST', `/api/brains/${encodeURIComponent(uid)}/export`, { json: { resumable } });
    setResult($('brains-action-result'), res, (d) => `Exported to ${d.exported_to}`);
  } catch (e) { show($('brains-action-result'), [text(e.message, 'error')]); }
}

async function onRegister() {
  const body = { artefact_path: $('brains-reg-path').value.trim(), brain_id: $('brains-reg-id').value.trim(),
                 brain_type: $('brains-reg-type').value };
  const parent = $('brains-reg-parent').value.trim();
  if (parent) body.parent_brain_uid = parent;
  const res = await call('POST', '/api/brains/register', { json: body });
  setResult($('brains-reg-result'), res, (d) => `Registered ${d.brain_id} as ${d.brain_uid}`);
  if (!res.error) loadList();
}

async function onImport() {
  const file = $('brains-import-file').files[0];
  if (!file) { show($('brains-import-result'), [text('Choose a .aipg file first.', 'error')]); return; }
  const res = await call('POST', '/api/brains/import', {
    body: file, headers: { 'content-type': 'application/octet-stream', 'x-filename': file.name },
  });
  setResult($('brains-import-result'), res, (d) => `Import ${d.result.status}: ${d.result.brain_id || ''}`);
  if (!res.error) loadList();
}

function continueBody(dryRun) {
  const body = { dry_run: dryRun, new_brain_id: $('brains-new-id').value.trim(), out_dir: $('brains-out').value.trim() };
  const steps = $('brains-steps').value;
  body.additional_steps = steps === '' ? NaN : Number(steps);
  return body;
}

async function onPlan(kind) {
  try {
    const uid = requireSelected();
    const res = await call('POST', `/api/brains/${encodeURIComponent(uid)}/${kind}`, { json: continueBody(true) });
    setResult($('brains-continue-result'), res, (d) => `Plan (no training started, nothing written): ${JSON.stringify(d)}`);
    $('brains-run-resume').disabled = !!res.error;
    $('brains-run-fork').disabled = !!res.error;
  } catch (e) { show($('brains-continue-result'), [text(e.message, 'error')]); }
}

async function onRun(kind) {
  try {
    const uid = requireSelected();
    if ($('brains-confirm').value.trim() !== state.brainId) {
      show($('brains-continue-result'), [text(`Type "${state.brainId}" exactly to confirm a real run.`, 'error')]);
      return;
    }
    const res = await call('POST', `/api/brains/${encodeURIComponent(uid)}/${kind}`, { json: continueBody(false) });
    setResult($('brains-continue-result'), res, (d) => `Run finished: ${JSON.stringify(d.result)}`);
  } catch (e) { show($('brains-continue-result'), [text(e.message, 'error')]); }
}

async function onAssessTransfer() {
  try {
    const uid = requireSelected();
    const body = { dry_run: true, target_agent: $('brains-target').value.trim(),
                   new_brain_id: $('brains-new-id').value.trim(), out_dir: $('brains-out').value.trim() };
    const res = await call('POST', `/api/brains/${encodeURIComponent(uid)}/transfer`, { json: body });
    setResult($('brains-continue-result'), res, (d) => `Compatibility: ${d.assessment.outcome}${d.assessment.message ? ` — ${d.assessment.message}` : ''}. Nothing written.`);
  } catch (e) { show($('brains-continue-result'), [text(e.message, 'error')]); }
}

// ---- evaluations (read and compare only: the server records nothing from this panel)
function parseMetrics(raw) {
  return raw.split(',').map((p) => p.trim()).filter(Boolean).map((p) => {
    const [name, dir] = p.split(':').map((s) => (s || '').trim());
    return [name || '', dir || ''];
  });
}

async function loadEvaluations(uid) {
  state.evalProtocol = null;
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/evaluations`);
  if (res.error) { show($('brains-evals'), [text(res.error, 'error')]); return; }
  const evals = res.data.evaluations;
  if (!evals.length) { show($('brains-evals'), [text('No evaluation records for this brain.', 'muted small')]); return; }
  show($('brains-evals'), [table(
    ['Created', 'Status', 'Protocol', 'Gate', 'Evaluation'],
    evals.map((e) => ({
      uid: e.status === 'valid' ? e.evaluation_uid : null,
      cells: [e.created_at, e.status === 'valid' ? 'valid' : `INVALID — ${e.message || ''}`,
              e.protocol_sha256 ? e.protocol_sha256.slice(0, 12) : null,
              (e.verdict && e.verdict.gate) || null, e.evaluation_uid || e.path],
    })),
    (row) => { if (row.uid) showEvalDetail(uid, row.uid); },
  )]);
}

async function showEvalDetail(uid, evalUid) {
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/evaluations/${encodeURIComponent(evalUid)}`);
  if (res.error) { show($('brains-eval-detail'), [text(res.error, 'error')]); return; }
  const d = res.data;
  state.evalProtocol = d.protocol;   // the comparison protocol is this record's own protocol
  show($('brains-eval-detail'), [
    text(`Evaluation ${d.evaluation_uid} · subject ${JSON.stringify(d.subject)}`),
    text(`Protocol ${JSON.stringify(d.protocol)}`, 'small'),
    text(`Seeds ${JSON.stringify(d.seeds)}`, 'small'),
    text(`Metrics ${JSON.stringify(d.metrics)}`),
    text(`Verdict ${JSON.stringify(d.verdict)}`),
  ]);
}

function compareLines(d) {
  if (d.status !== 'compared') return [text(`No comparison: ${d.status}${d.missing ? ` (missing ${d.missing.join(', ')})` : ''}.`, 'muted small')];
  const lines = [text(`Overall: ${d.overall}`)];
  for (const [name, m] of Object.entries(d.metrics || {})) {
    lines.push(text(`${name}: ${m.child} vs ${m.parent} (Δ ${m.delta}, ${m.direction} is better) → ${m.verdict}`, 'small'));
  }
  return lines;
}

async function onRegression() {
  try {
    const uid = requireSelected();
    const params = new URLSearchParams({ metrics: $('brains-eval-metrics').value.trim(), tolerance: $('brains-eval-tol').value || '0' });
    const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/regression?${params}`);
    if (res.error) { show($('brains-eval-result'), [text(`Refused — ${res.error}`, 'error')]); return; }
    const d = res.data;
    const lines = [text(`Against parent ${d.parent_uid}: ${d.protocols} protocol(s), regressed ${d.regressed}. ${JSON.stringify(d.counts)}`)];
    for (const r of d.results) {
      lines.push(text(`${r.protocol_sha256.slice(0, 12)} — ${r.status === 'compared' ? r.overall : r.status}`, 'small'));
    }
    show($('brains-eval-result'), lines);
  } catch (e) { show($('brains-eval-result'), [text(e.message, 'error')]); }
}

async function onBaselineRecords() {
  const name = $('brains-eval-baseline').value.trim();
  const res = await call('GET', `/api/baselines/${encodeURIComponent(name)}/evaluations`);
  if (res.error) { show($('brains-eval-result'), [text(`Refused — ${res.error}`, 'error')]); return; }
  show($('brains-eval-result'), [text(`Baseline ${name}: ${res.data.evaluations.length} record(s), read-only.`)]);
}

async function onBaselineCompare() {
  try {
    const uid = requireSelected();
    if (!state.evalProtocol) {
      show($('brains-eval-result'), [text('Open an evaluation record first: its protocol is the comparison protocol.', 'error')]);
      return;
    }
    const name = $('brains-eval-baseline').value.trim();
    const res = await call('POST', '/api/evaluations/compare', { json: {
      child: { brain_uid: uid }, parent: { baseline: name }, protocol: state.evalProtocol,
      metric_specs: parseMetrics($('brains-eval-metrics').value), tolerance: Number($('brains-eval-tol').value || 0),
    } });
    if (res.error) { show($('brains-eval-result'), [text(`Refused — ${res.error}`, 'error')]); return; }
    show($('brains-eval-result'), compareLines(res.data));
  } catch (e) { show($('brains-eval-result'), [text(e.message, 'error')]); }
}

async function loadRetention(uid) {
  const res = await call('GET', `/api/brains/${encodeURIComponent(uid)}/retention`);
  if (res.error) { show($('brains-retention'), [text(res.error, 'error')]); return; }
  const d = res.data;
  const nodes = [text(`Training log: ${d.run_log.status} (${d.run_log.file}). Gate records: ${d.gate_records.length}. `
    + `Gate checks in log: ${d.gate_checks.length}. Retention checks: ${d.retention_checks.length}, failed ${d.retention_failures}.`)];
  if (d.retention_checks.length) {
    nodes.push(table(['Iteration', 'Stage', 'Passed', 'Protocol matches'],
      d.retention_checks.map((c) => ({ cells: [c.iteration, c.stage_id, c.passed, c.protocol_matches] }))));
  }
  show($('brains-retention'), nodes);
}

export function initBrainsPanel() {
  if (!$('tab-brains')) return;
  $('brains-eval-regress').addEventListener('click', onRegression);
  $('brains-eval-baseline-go').addEventListener('click', onBaselineRecords);
  $('brains-eval-baseline-cmp').addEventListener('click', onBaselineCompare);
  $('brains-refresh').addEventListener('click', loadList);
  $('brains-q').addEventListener('change', loadList);
  $('brains-type').addEventListener('change', loadList);
  $('brains-load').addEventListener('click', onLoad);
  $('brains-export').addEventListener('click', onExport);
  $('brains-reg-go').addEventListener('click', onRegister);
  $('brains-import-go').addEventListener('click', onImport);
  $('brains-plan-resume').addEventListener('click', () => onPlan('resume'));
  $('brains-plan-fork').addEventListener('click', () => onPlan('fork'));
  $('brains-plan-transfer').addEventListener('click', onAssessTransfer);
  $('brains-run-resume').addEventListener('click', () => onRun('resume'));
  $('brains-run-fork').addEventListener('click', () => onRun('fork'));
  loadList();
}

initBrainsPanel();
