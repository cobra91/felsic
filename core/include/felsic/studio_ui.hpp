// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

namespace felsic::ui {

inline constexpr const char* kStudioHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Felsic Studio — Dual-GPU Multimodal Engine</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1c232d;
    --border: #2a3441;
    --text: #e6edf3;
    --muted: #8b949e;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --green: #3fb950;
    --red: #f85149;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 20px; border-bottom: 1px solid var(--border); background: #0a0e14;
    gap: 16px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand img { width: 32px; height: 32px; border-radius: 6px; }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .brand span { color: var(--muted); font-size: 12px; }
  .gpu-bar { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .gpu-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 10px; min-width: 195px; font-size: 12px;
  }
  .gpu-top { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 4px; }
  .gpu-idx { color: var(--cyan); font-weight: 600; }
  .gpu-idx.media { color: var(--amber); }
  .bar { height: 5px; background: #26303d; border-radius: 99px; overflow: hidden; }
  .bar > i { display: block; height: 100%; background: linear-gradient(90deg, var(--cyan), var(--amber)); }
  .mode-btn {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 12px;
  }
  .mode-btn.cross { border-color: var(--cyan); color: var(--cyan); }
  .mode-btn.split { border-color: var(--amber); color: var(--amber); }
  nav.tabs {
    display: flex; gap: 4px; padding: 10px 20px 0; border-bottom: 1px solid var(--border);
  }
  nav.tabs button {
    background: transparent; border: none; color: var(--muted); cursor: pointer;
    padding: 10px 16px; font-weight: 600; border-bottom: 2px solid transparent;
  }
  nav.tabs button.active { color: var(--text); border-bottom-color: var(--cyan); }
  main { flex: 1; padding: 20px; max-width: 1200px; width: 100%; margin: 0 auto; }
  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }
  .hidden { display: none !important; }
  .grid-2 { display: grid; grid-template-columns: 360px 1fr; gap: 16px; }
  @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; }
  input, textarea, select {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font-family: inherit; font-size: 13px;
  }
  textarea { resize: vertical; min-height: 84px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .primary {
    margin-top: 12px; width: 100%; padding: 10px; border: none; border-radius: 8px;
    background: linear-gradient(90deg, var(--cyan), #0284c7); color: #051019;
    font-weight: 700; cursor: pointer; font-size: 13px;
  }
  .primary.amber { background: linear-gradient(90deg, var(--amber), #d97706); }
  .preview {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 360px; background: var(--bg); border: 1px dashed var(--border); border-radius: 8px;
    padding: 12px; text-align: center;
  }
  .preview img { max-width: 100%; max-height: 520px; border-radius: 6px; }
  .chat-log {
    height: 360px; overflow-y: auto; background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px; margin-bottom: 10px; display: flex; flex-direction: column; gap: 8px;
  }
  .msg { padding: 8px 12px; border-radius: 8px; max-width: 85%; font-size: 13px; white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: #1e3a5f; }
  .msg.bot { align-self: flex-start; background: var(--panel-2); border: 1px solid var(--border); }
  .msg.err { align-self: flex-start; background: #3b1719; border: 1px solid var(--red); color: #ffb4b0; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600;
    background: #26303d; color: var(--text);
  }
  .badge.completed { background: #163b22; color: var(--green); }
  .badge.running, .badge.queued { background: #14324a; color: var(--cyan); }
  .badge.failed, .badge.rejected { background: #42191c; color: var(--red); }
  footer {
    border-top: 1px solid var(--border); padding: 10px 20px; font-size: 12px;
    color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <img src="/assets/felsic-logo.png" alt="Felsic" onerror="this.style.display='none'" />
    <div>
      <h1>Felsic Studio</h1>
      <span>Native C++/CUDA Dual-GPU Engine</span>
    </div>
  </div>
  <div class="gpu-bar" id="gpuBar"></div>
  <button class="mode-btn cross" id="modeToggle" onclick="toggleMode()">Mode: cross</button>
</header>

<nav class="tabs">
  <button class="active" data-tab="image" onclick="showTab('image')">Image (Klein 9B)</button>
  <button data-tab="chat" onclick="showTab('chat')">Chat (Strata LLM)</button>
  <button data-tab="jobs" onclick="showTab('jobs')">Jobs &amp; Status</button>
</nav>

<main>
  <section id="tab-image" class="panel">
    <div class="grid-2">
      <div>
        <label>Prompt</label>
        <textarea id="imgPrompt" placeholder="A crystalline obsidian mountain under auroras, volumetric lighting, photorealistic">A crystalline quartz prism split into cyan and amber light inside a dark minimalist studio</textarea>
        <div class="row">
          <div><label>Width</label><input id="imgW" type="number" value="512" step="64" min="256" max="1536" /></div>
          <div><label>Height</label><input id="imgH" type="number" value="512" step="64" min="256" max="1536" /></div>
        </div>
        <div class="row">
          <div><label>Steps</label><input id="imgSteps" type="number" value="4" min="1" max="30" /></div>
          <div><label>Seed</label><input id="imgSeed" type="number" value="42" /></div>
        </div>
        <button class="primary amber" onclick="generateImage()">Generate on Media GPU</button>
        <div id="imgStatus" style="margin-top:10px;font-size:12px;color:var(--muted)">Ready.</div>
      </div>
      <div class="preview" id="imgPreview">
        <span style="color:var(--muted);font-size:13px">Rendered Klein 9B output will appear here.</span>
      </div>
    </div>
  </section>

  <section id="tab-chat" class="panel hidden">
    <div class="chat-log" id="chatLog">
      <div class="msg bot">Connected to Felsic daemon. Attach Strata via <code>--strata-url http://127.0.0.1:8080</code> for live LLM replies.</div>
    </div>
    <div style="display:flex;gap:8px">
      <input id="chatInput" placeholder="Ask Strata LLM..." onkeydown="if(event.key==='Enter')sendChat()" />
      <button class="primary" style="margin:0;width:140px" onclick="sendChat()">Send</button>
    </div>
  </section>

  <section id="tab-jobs" class="panel hidden">
    <table>
      <thead><tr><th>ID</th><th>Kind</th><th>Model</th><th>GPU</th><th>Status</th><th>Time (ms)</th><th>Message</th></tr></thead>
      <tbody id="jobsBody"><tr><td colspan="7" style="color:var(--muted)">No jobs yet.</td></tr></tbody>
    </table>
  </section>
</main>

<footer>
  <span><strong>Felsic</strong> v0.1.0 &copy; 2026 cobra91 &middot; Core: AGPL-3.0 + Sec. 7(b) &middot; Kernels: Source-Available</span>
  <span>Upstream LLM Engine: <strong>Strata</strong> (MIT) &copy; 2026 Niko1221 &amp; contributors</span>
</footer>

<script>
let currentMode = 'cross';
function showTab(name) {
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  ['image','chat','jobs'].forEach(t => document.getElementById('tab-' + t).classList.toggle('hidden', t !== name));
  if (name === 'jobs') refreshJobs();
}
function fmtGiB(bytes) { return (bytes / (1024 ** 3)).toFixed(1) + ' GiB'; }
async function refreshGpus() {
  try {
    const r = await fetch('/v1/system/gpus');
    const data = await r.json();
    currentMode = data.mode;
    const btn = document.getElementById('modeToggle');
    btn.textContent = 'Mode: ' + currentMode;
    btn.className = 'mode-btn ' + currentMode;
    const bar = document.getElementById('gpuBar');
    if (!data.gpus.length) { bar.innerHTML = '<div class="gpu-card">No CUDA GPU detected</div>'; return; }
    bar.innerHTML = data.gpus.map(g => {
      const used = Math.max(0, g.total_vram_bytes - g.free_vram_bytes) + g.leased_vram_bytes;
      const pct = Math.min(100, (used / Math.max(1, g.total_vram_bytes)) * 100);
      const role = (currentMode === 'cross' && data.gpus.length >= 2) ? (g.index === 0 ? 'LLM' : 'Media') : 'Split/Shared';
      const cls = (role === 'Media') ? 'gpu-idx media' : 'gpu-idx';
      return `<div class="gpu-card">
        <div class="gpu-top"><span class="${cls}">GPU ${g.index} (${role})</span><span>${fmtGiB(g.free_vram_bytes)} free</span></div>
        <div style="color:var(--muted);margin-bottom:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${g.name}</div>
        <div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div>
      </div>`;
    }).join('');
  } catch (e) {}
}
async function toggleMode() {
  const next = currentMode === 'cross' ? 'split' : 'cross';
  await fetch('/v1/system/mode', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({mode: next}) });
  refreshGpus();
}
async function generateImage() {
  const status = document.getElementById('imgStatus');
  const preview = document.getElementById('imgPreview');
  const payload = {
    model: 'klein-9b',
    prompt: document.getElementById('imgPrompt').value,
    width: parseInt(document.getElementById('imgW').value, 10) || 512,
    height: parseInt(document.getElementById('imgH').value, 10) || 512,
    steps: parseInt(document.getElementById('imgSteps').value, 10) || 4,
    seed: parseInt(document.getElementById('imgSeed').value, 10) || 42
  };
  status.textContent = 'Submitting job...';
  const r = await fetch('/v1/images/generations', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  const job = await r.json();
  if (!r.ok) {
    status.textContent = 'Rejected (' + r.status + '): ' + (job.message || job.error || 'error');
    return;
  }
  status.textContent = `Job #${job.id} queued on GPU ${job.gpu_index}...`;
  preview.innerHTML = `<span style="color:var(--cyan)">Rendering Job #${job.id} on GPU ${job.gpu_index}...</span>`;
  const timer = setInterval(async () => {
    const jr = await fetch('/v1/jobs/' + job.id);
    const j = await jr.json();
    refreshGpus();
    if (j.status === 'completed') {
      clearInterval(timer);
      status.textContent = `Completed Job #${j.id} on GPU ${j.gpu_index} in ${j.elapsed_ms} ms.`;
      preview.innerHTML = `<img src="${j.output_url}?t=${Date.now()}" alt="Klein 9B output" />`;
    } else if (j.status === 'failed' || j.status === 'rejected') {
      clearInterval(timer);
      status.textContent = `Job #${j.id} ${j.status}: ${j.message}`;
      preview.innerHTML = `<span style="color:var(--red)">${j.message}</span>`;
    } else {
      status.textContent = `Job #${j.id}: ${j.status} on GPU ${j.gpu_index}...`;
    }
  }, 1000);
}
async function sendChat() {
  const input = document.getElementById('chatInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  const log = document.getElementById('chatLog');
  log.innerHTML += `<div class="msg user">${text.replace(/</g,'&lt;')}</div>`;
  log.scrollTop = log.scrollHeight;
  const r = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ model: 'strata-llm', stream: false, messages: [{role:'user', content:text}] })
  });
  const txt = await r.text();
  let reply = txt, cls = 'bot';
  if (!r.ok) cls = 'err';
  try {
    const j = JSON.parse(txt);
    if (j.choices && j.choices[0] && j.choices[0].message) reply = j.choices[0].message.content;
    else if (j.error) reply = j.error + (j.hint ? ' — ' + j.hint : '');
  } catch (e) {}
  log.innerHTML += `<div class="msg ${cls}">${String(reply).replace(/</g,'&lt;')}</div>`;
  log.scrollTop = log.scrollHeight;
}
async function refreshJobs() {
  const r = await fetch('/v1/jobs');
  const data = await r.json();
  const body = document.getElementById('jobsBody');
  if (!data.jobs.length) { body.innerHTML = '<tr><td colspan="7" style="color:var(--muted)">No jobs yet.</td></tr>'; return; }
  body.innerHTML = data.jobs.slice().reverse().map(j =>
    `<tr><td>#${j.id}</td><td>${j.kind}</td><td>${j.model_id}</td><td>${j.gpu_index}</td>` +
    `<td><span class="badge ${j.status}">${j.status}</span></td><td>${j.elapsed_ms}</td><td>${j.message}</td></tr>`
  ).join('');
}
refreshGpus();
setInterval(refreshGpus, 2500);
</script>
</body>
</html>
)HTML";

} // namespace felsic::ui
