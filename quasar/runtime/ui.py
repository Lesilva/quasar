"""Zero-dependency local web playground (`quasar ui`).

Serves a single-file dark-mode chat, multimodal vision, thinking-fold, and live
telemetry web UI using only the Python standard library (`http.server` + `urllib`).
Proxies OpenAI chat streaming and Prometheus metrics to a running Quasar server so
remote API keys stay server-side.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from quasar import __version__

_METRIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "gen_throughput": re.compile(r"^sglang:gen_throughput(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
    "spec_accept_length": re.compile(r"^sglang:spec_accept_length(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
    "token_usage": re.compile(r"^sglang:token_usage(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
    "cache_hit_rate": re.compile(r"^sglang:cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
    "running_reqs": re.compile(r"^sglang:num_running_reqs(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
    "queue_reqs": re.compile(r"^sglang:num_queue_reqs(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M),
}


def parse_prometheus_telemetry(text: str) -> dict[str, float | None]:
    """Extract key Quasar/SGLang runtime metrics from raw Prometheus scrape text."""
    out: dict[str, float | None] = {}
    for key, pat in _METRIC_PATTERNS.items():
        m = pat.search(text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                out[key] = None
        else:
            out[key] = None
    return out


def _render_ui_html(backend_url: str) -> str:
    safe_backend = backend_url.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Quasar v{__version__} · Local Playground</title>
<style>
  :root {{
    --bg: #070b14; --panel: #0d1424; --card: #111b30; --border: #1e293b;
    --text: #f1f5f9; --muted: #94a3b8; --cyan: #38bdf8; --violet: #c084fc;
    --green: #34d399; --amber: #fbbf24; --red: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; height: 100vh; display: flex; flex-direction: column;
    background: radial-gradient(circle at top left, #0f172a, var(--bg) 55%);
    color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 18px; border-bottom: 1px solid var(--border);
    background: rgba(13, 20, 36, 0.92); backdrop-filter: blur(8px); flex-wrap: wrap;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 800; letter-spacing: .5px;
    background: linear-gradient(90deg, var(--cyan), var(--violet)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--amber); box-shadow: 0 0 8px var(--amber); }}
  .dot.ok {{ background: var(--green); box-shadow: 0 0 8px var(--green); }}
  .dot.err {{ background: var(--red); box-shadow: 0 0 8px var(--red); }}
  .telemetry {{ display: flex; gap: 8px; flex-wrap: wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .pill {{ background: var(--card); border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; color: var(--muted); }}
  .pill b {{ color: var(--cyan); font-weight: 700; }}
  .pill.v b {{ color: var(--violet); }}
  .pill.g b {{ color: var(--green); }}
  .workspace {{ flex: 1; display: flex; min-height: 0; }}
  aside {{
    width: 270px; border-right: 1px solid var(--border); background: rgba(13, 20, 36, 0.72);
    padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }}
  @media (max-width: 820px) {{ aside {{ display: none; }} }}
  label {{ display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); }}
  select, input[type="number"], input[type="text"], textarea.sys {{
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 9px; font-size: 13px; font-family: inherit;
  }}
  .row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12.5px; color: var(--text); }}
  .btn {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 12.5px; cursor: pointer; font-weight: 600;
  }}
  .btn:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  .btn.primary {{ background: linear-gradient(135deg, #0284c7, #6366f1); border: none; color: #fff; }}
  .btn.primary:hover {{ opacity: .92; color: #fff; }}
  main {{ flex: 1; display: flex; flex-direction: column; min-width: 0; }}
  #messages {{
    flex: 1; overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 14px;
  }}
  .empty {{
    margin: auto; text-align: center; max-width: 540px; color: var(--muted);
  }}
  .empty h2 {{ color: var(--text); margin-bottom: 6px; font-size: 20px; }}
  .msg {{ max-width: 860px; width: 100%; margin: 0 auto; padding: 13px 16px; border-radius: 12px; border: 1px solid var(--border); line-height: 1.55; font-size: 14.5px; }}
  .msg.user {{ background: #101e36; border-color: #1e3a5f; }}
  .msg.assistant {{ background: var(--panel); }}
  .msg-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace; }}
  .msg-body {{ white-space: pre-wrap; word-break: break-word; }}
  .msg-body pre {{ background: #050810; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; white-space: pre; }}
  .msg-body code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; background: rgba(56,189,248,0.1); padding: 1px 4px; border-radius: 4px; }}
  .msg-body pre code {{ background: none; padding: 0; }}
  details.think {{ margin-bottom: 9px; background: rgba(192,132,252,0.06); border: 1px solid rgba(192,132,252,0.25); border-radius: 8px; padding: 6px 10px; }}
  details.think summary {{ cursor: pointer; font-size: 12px; font-weight: 600; color: var(--violet); user-select: none; }}
  details.think .think-body {{ margin-top: 6px; font-size: 12.5px; color: #cbd5e1; white-space: pre-wrap; }}
  .thumb-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
  .thumb {{ position: relative; display: inline-block; }}
  .thumb img {{ max-height: 84px; border-radius: 8px; border: 1px solid var(--border); }}
  .thumb button {{ position: absolute; top: -6px; right: -6px; border-radius: 50%; width: 20px; height: 20px; border: none; background: var(--red); color: #fff; cursor: pointer; font-size: 11px; }}
  .composer {{
    border-top: 1px solid var(--border); padding: 12px 18px; background: rgba(13, 20, 36, 0.92);
  }}
  .composer-inner {{ max-width: 860px; margin: 0 auto; }}
  .input-box {{
    display: flex; gap: 8px; align-items: flex-end; background: var(--bg);
    border: 1px solid var(--border); border-radius: 12px; padding: 8px 10px;
  }}
  .input-box.drag {{ border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56,189,248,0.25); }}
  #prompt {{
    flex: 1; background: transparent; border: none; color: var(--text); resize: none;
    outline: none; font-family: inherit; font-size: 14.5px; min-height: 42px; max-height: 180px;
  }}
  .hint {{ font-size: 11.5px; color: var(--muted); margin-top: 6px; display: flex; justify-content: space-between; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="statusDot" class="dot" title="Connecting..."></span>
    <h1>QUASAR v{__version__}</h1>
    <span style="font-size:12px;color:var(--muted);font-family:ui-monospace,monospace;">{safe_backend}</span>
  </div>
  <div class="telemetry">
    <span class="pill">Decode <b id="mTps">--</b> tok/s</span>
    <span class="pill v">Accept <b id="mAcc">--</b></span>
    <span class="pill">NVFP4 KV <b id="mKv">--</b></span>
    <span class="pill g">Cache Hit <b id="mHit">--</b></span>
    <span class="pill">Reqs <b id="mReq">0</b></span>
  </div>
</header>
<div class="workspace">
  <aside>
    <label>Model
      <select id="modelSel"><option value="">Loading...</option></select>
    </label>
    <label>Temperature (<span id="tempVal">0.6</span>)
      <input id="temp" type="range" min="0" max="1.5" step="0.05" value="0.6" />
    </label>
    <label>Max Tokens
      <input id="maxTok" type="number" min="16" max="32768" step="64" value="2048" />
    </label>
    <div class="row">
      <span>Enable Thinking</span>
      <input id="thinking" type="checkbox" checked />
    </div>
    <label>System Prompt
      <textarea id="sysPrompt" class="sys" rows="3" placeholder="Optional system instructions..."></textarea>
    </label>
    <div style="display:flex;flex-direction:column;gap:8px;margin-top:4px;">
      <button class="btn" id="clearBtn">Clear Conversation</button>
      <button class="btn" id="curlBtn">Copy curl Command</button>
      <button class="btn" id="svgBtn">Download Session SVG</button>
    </div>
    <div style="margin-top:auto;font-size:11.5px;color:var(--muted);line-height:1.45;">
      Drag &amp; drop or paste images into the prompt box for Qwen4 / Qwen3.8 multimodal VL.<br/>
      Zero-dependency Python stdlib UI.
    </div>
  </aside>
  <main>
    <div id="messages">
      <div class="empty" id="emptyState">
        <h2>Quasar Local Playground</h2>
        <p>Streaming chat, collapsible thinking blocks, multimodal image drag-and-drop, and live SM12x telemetry directly against your Quasar endpoint.</p>
      </div>
    </div>
    <div class="composer">
      <div class="composer-inner">
        <div id="thumbs" class="thumb-row"></div>
        <div id="dropZone" class="input-box">
          <input id="fileInput" type="file" accept="image/*" multiple hidden />
          <button class="btn" id="imgBtn" title="Attach image for VL">Image</button>
          <textarea id="prompt" placeholder="Ask anything, paste an image, or drop a screenshot... (Enter to send, Shift+Enter newline)"></textarea>
          <button class="btn primary" id="sendBtn">Send</button>
        </div>
        <div class="hint">
          <span id="lastStats">Ready</span>
          <span>Enter = Send · Shift+Enter = Newline · Ctrl+V = Paste Image</span>
        </div>
      </div>
    </div>
  </main>
</div>
<script>
const messagesEl = document.getElementById('messages');
const emptyEl = document.getElementById('emptyState');
const modelSel = document.getElementById('modelSel');
const tempEl = document.getElementById('temp');
const tempVal = document.getElementById('tempVal');
const maxTokEl = document.getElementById('maxTok');
const thinkEl = document.getElementById('thinking');
const sysEl = document.getElementById('sysPrompt');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const thumbsEl = document.getElementById('thumbs');
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const lastStatsEl = document.getElementById('lastStats');

let history = [];
let pendingImages = [];
let activeAbort = null;
let lastPerf = {{ model: 'quasar', ttftMs: 0, tps: 0, tokens: 0 }};

tempEl.oninput = () => tempVal.textContent = tempEl.value;

function esc(s) {{
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function renderMd(raw) {{
  const parts = raw.split(/(```[\\s\\S]*?```)/g);
  return parts.map(p => {{
    if (p.startsWith('```') && p.endsWith('```')) {{
      const inner = p.slice(3, -3).replace(/^[^\\n]*\\n/, '');
      return '<pre><code>' + esc(inner) + '</code></pre>';
    }}
    return esc(p).replace(/`([^`]+)`/g, '<code>$1</code>');
  }}).join('');
}}

function renderThumbs() {{
  thumbsEl.innerHTML = '';
  pendingImages.forEach((src, i) => {{
    const d = document.createElement('div');
    d.className = 'thumb';
    d.innerHTML = `<img src="${{src}}" /><button title="Remove">&times;</button>`;
    d.querySelector('button').onclick = () => {{ pendingImages.splice(i, 1); renderThumbs(); }};
    thumbsEl.appendChild(d);
  }});
}}

function addFiles(files) {{
  Array.from(files || []).forEach(f => {{
    if (!f.type || !f.type.startsWith('image/')) return;
    const reader = new FileReader();
    reader.onload = () => {{ pendingImages.push(reader.result); renderThumbs(); }};
    reader.readAsDataURL(f);
  }});
}}

document.getElementById('imgBtn').onclick = () => fileInput.click();
fileInput.onchange = () => {{ addFiles(fileInput.files); fileInput.value = ''; }};
dropZone.ondragover = e => {{ e.preventDefault(); dropZone.classList.add('drag'); }};
dropZone.ondragleave = () => dropZone.classList.remove('drag');
dropZone.ondrop = e => {{ e.preventDefault(); dropZone.classList.remove('drag'); addFiles(e.dataTransfer.files); }};
promptEl.onpaste = e => {{
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  const imgs = [];
  for (const it of items) {{ if (it.type && it.type.startsWith('image/')) imgs.push(it.getAsFile()); }}
  if (imgs.length) addFiles(imgs);
}};

async function loadModels() {{
  try {{
    const r = await fetch('/api/models');
    const j = await r.json();
    const list = (j.data || []).map(x => x.id);
    if (list.length) {{
      modelSel.innerHTML = list.map(id => `<option value="${{esc(id)}}">${{esc(id)}}</option>`).join('');
      document.getElementById('statusDot').className = 'dot ok';
      return;
    }}
  }} catch {{}}
  document.getElementById('statusDot').className = 'dot err';
}}

async function pollMetrics() {{
  try {{
    const r = await fetch('/api/metrics');
    if (!r.ok) throw new Error();
    const m = await r.json();
    document.getElementById('statusDot').className = m.healthy ? 'dot ok' : 'dot err';
    document.getElementById('mTps').textContent = m.gen_throughput != null ? m.gen_throughput.toFixed(1) : '--';
    document.getElementById('mAcc').textContent = m.spec_accept_length != null ? m.spec_accept_length.toFixed(2) : '--';
    document.getElementById('mKv').textContent = m.token_usage != null ? (m.token_usage * 100).toFixed(1) + '%' : '--';
    document.getElementById('mHit').textContent = m.cache_hit_rate != null ? (m.cache_hit_rate * 100).toFixed(1) + '%' : '--';
    document.getElementById('mReq').textContent = m.running_reqs != null ? Math.round(m.running_reqs) : '0';
  }} catch {{
    document.getElementById('statusDot').className = 'dot err';
  }}
}}

function appendMessage(role, text, images = []) {{
  if (emptyEl) emptyEl.style.display = 'none';
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const head = document.createElement('div');
  head.className = 'msg-head';
  head.innerHTML = `<span>${{role.toUpperCase()}}</span><span class="meta"></span>`;
  wrap.appendChild(head);
  if (images.length) {{
    const tr = document.createElement('div');
    tr.className = 'thumb-row';
    images.forEach(src => {{ const im = document.createElement('img'); im.src = src; im.style.maxHeight='120px'; im.style.borderRadius='8px'; tr.appendChild(im); }});
    wrap.appendChild(tr);
  }}
  const thinkBox = document.createElement('details');
  thinkBox.className = 'think';
  thinkBox.style.display = 'none';
  thinkBox.innerHTML = '<summary>Thinking</summary><div class="think-body"></div>';
  wrap.appendChild(thinkBox);
  const body = document.createElement('div');
  body.className = 'msg-body';
  body.innerHTML = renderMd(text);
  wrap.appendChild(body);
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return {{ wrap, meta: head.querySelector('.meta'), thinkBox, thinkBody: thinkBox.querySelector('.think-body'), body }};
}}

async function send() {{
  if (activeAbort) {{ activeAbort.abort(); activeAbort = null; sendBtn.textContent = 'Send'; return; }}
  const text = promptEl.value.trim();
  if (!text && !pendingImages.length) return;
  const imgs = pendingImages.slice();
  pendingImages = [];
  renderThumbs();
  promptEl.value = '';

  let userContent = text;
  if (imgs.length) {{
    userContent = [];
    imgs.forEach(url => userContent.push({{ type: 'image_url', image_url: {{ url }} }}));
    if (text) userContent.push({{ type: 'text', text }});
  }}
  history.push({{ role: 'user', content: userContent }});
  appendMessage('user', text || '[Image]', imgs);

  const reqMsgs = [];
  if (sysEl.value.trim()) reqMsgs.push({{ role: 'system', content: sysEl.value.trim() }});
  reqMsgs.push(...history);

  const model = modelSel.value || 'qwen4-35b-a3b';
  const payload = {{
    model,
    messages: reqMsgs,
    temperature: parseFloat(tempEl.value),
    max_tokens: parseInt(maxTokEl.value, 10) || 2048,
    stream: true,
    stream_options: {{ include_usage: true }},
    chat_template_kwargs: {{ enable_thinking: thinkEl.checked }},
  }};

  const ui = appendMessage('assistant', '');
  activeAbort = new AbortController();
  sendBtn.textContent = 'Stop';
  const t0 = performance.now();
  let tFirst = null;
  let contentAcc = '';
  let reasonAcc = '';
  let outTok = 0;

  try {{
    const resp = await fetch('/api/chat', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload),
      signal: activeAbort.signal,
    }});
    if (!resp.ok) throw new Error('HTTP ' + resp.status + ': ' + await resp.text());
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {{
      const {{ done, value }} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {{ stream: true }});
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {{
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const data = trimmed.slice(5).trim();
        if (data === '[DONE]') continue;
        try {{
          const obj = JSON.parse(data);
          if (obj.usage && obj.usage.completion_tokens) outTok = obj.usage.completion_tokens;
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (!delta) continue;
          if ((delta.content || delta.reasoning_content) && tFirst === null) tFirst = performance.now();
          if (delta.reasoning_content) reasonAcc += delta.reasoning_content;
          if (delta.content) contentAcc += delta.content;
          outTok = Math.max(outTok, Math.round((contentAcc.length + reasonAcc.length) / 3.8));
        }} catch {{}}
      }}
      let dispThink = reasonAcc;
      let dispMain = contentAcc;
      const m = contentAcc.match(/^<think>([\\s\\S]*?)(?:<\\/think>([\\s\\S]*))?$/);
      if (m) {{ dispThink = (reasonAcc ? reasonAcc + '\\n' : '') + m[1]; dispMain = m[2] || ''; }}
      if (dispThink) {{ ui.thinkBox.style.display = 'block'; ui.thinkBody.textContent = dispThink; }}
      ui.body.innerHTML = renderMd(dispMain);
      const dtS = Math.max(0.001, (performance.now() - (tFirst || t0)) / 1000);
      const tps = outTok / dtS;
      const ttft = tFirst ? Math.round(tFirst - t0) : 0;
      ui.meta.textContent = `TTFT ${{ttft}}ms · ${{tps.toFixed(1)}} tok/s · ${{outTok}} tok`;
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }}
    const dtS = Math.max(0.001, (performance.now() - (tFirst || t0)) / 1000);
    const tps = outTok / dtS;
    const ttft = tFirst ? Math.round(tFirst - t0) : 0;
    lastPerf = {{ model, ttftMs: ttft, tps, tokens: outTok }};
    lastStatsEl.textContent = `Last turn: ${{model}} · TTFT ${{ttft}}ms · ${{tps.toFixed(1)}} tok/s · ${{outTok}} tok`;
    history.push({{ role: 'assistant', content: contentAcc }});
  }} catch (err) {{
    if (err.name !== 'AbortError') ui.body.textContent = 'Error: ' + err.message;
  }} finally {{
    activeAbort = null;
    sendBtn.textContent = 'Send';
  }}
}}

sendBtn.onclick = send;
promptEl.onkeydown = e => {{ if (e.key === 'Enter' && !e.shiftKey) {{ e.preventDefault(); send(); }} }};
document.getElementById('clearBtn').onclick = () => {{
  history = [];
  messagesEl.innerHTML = '';
  if (emptyEl) {{ messagesEl.appendChild(emptyEl); emptyEl.style.display = 'block'; }}
}};
document.getElementById('curlBtn').onclick = () => {{
  const m = modelSel.value || 'qwen4-35b-a3b';
  const cmd = `curl -sS {safe_backend}/v1/chat/completions -H "Content-Type: application/json" -d '{{"model":"${{m}}","messages":[{{"role":"user","content":"Hello Quasar!"}}],"max_tokens":256}}'`;
  navigator.clipboard.writeText(cmd).then(() => lastStatsEl.textContent = 'Copied curl command to clipboard!');
}};
document.getElementById('svgBtn').onclick = () => {{
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="760" height="190" viewBox="0 0 760 190"><rect width="760" height="190" rx="14" fill="#070b14" stroke="#1e293b" stroke-width="2"/><text x="28" y="44" fill="#38bdf8" font-family="system-ui,sans-serif" font-size="20" font-weight="800">QUASAR v{__version__} · LIVE SESSION</text><text x="28" y="74" fill="#94a3b8" font-family="monospace" font-size="13">Model: ${{esc(lastPerf.model)}}</text><text x="28" y="128" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="30" font-weight="800">${{lastPerf.tps.toFixed(1)}} tok/s</text><text x="260" y="128" fill="#c084fc" font-family="system-ui,sans-serif" font-size="30" font-weight="800">TTFT ${{lastPerf.ttftMs}} ms</text><text x="510" y="128" fill="#34d399" font-family="system-ui,sans-serif" font-size="30" font-weight="800">${{lastPerf.tokens}} tok</text><text x="28" y="166" fill="#64748b" font-family="monospace" font-size="11.5">github.com/Lesilva/quasar · Blackwell SM12x Runtime</text></svg>`;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([svg], {{ type: 'image/svg+xml' }}));
  a.download = 'quasar-session-card.svg';
  a.click();
}};

loadModels();
pollMetrics();
setInterval(pollMetrics, 2000);
</script>
</body>
</html>
"""


def create_ui_server(
    *,
    backend_url: str = "http://127.0.0.1:30000",
    host: str = "127.0.0.1",
    port: int = 7860,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Create a configured zero-dependency `quasar ui` ThreadingHTTPServer."""
    base = backend_url.rstrip("/")
    html_bytes = _render_ui_html(base).encode("utf-8")
    auth_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    class QuasarUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/models":
                try:
                    req = urllib.request.Request(f"{base}/v1/models", headers=auth_headers)
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        raw = resp.read()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc), "data": []})
                return

            if self.path == "/api/metrics":
                healthy = False
                parsed: dict[str, Any] = {k: None for k in _METRIC_PATTERNS}
                try:
                    hreq = urllib.request.Request(f"{base}/health", headers=auth_headers)
                    with urllib.request.urlopen(hreq, timeout=2) as hresp:
                        healthy = hresp.status == 200
                except Exception:
                    healthy = False
                try:
                    mreq = urllib.request.Request(f"{base}/metrics", headers=auth_headers)
                    with urllib.request.urlopen(mreq, timeout=2) as mresp:
                        parsed = parse_prometheus_telemetry(mresp.read().decode("utf-8", errors="ignore"))
                        healthy = True
                except Exception:
                    pass
                parsed["healthy"] = healthy
                self._send_json(HTTPStatus.OK, parsed)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            headers = {"Content-Type": "application/json", **auth_headers}
            req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    ctype = resp.headers.get("Content-Type", "text/event-stream")
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    while True:
                        chunk = resp.read(256)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except urllib.error.HTTPError as exc:
                err_body = exc.read()
                self.send_response(exc.code)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), QuasarUIHandler)


def run_ui(
    *,
    url: str = "http://127.0.0.1:30000",
    host: str = "127.0.0.1",
    port: int = 7860,
    api_key: str | None = None,
    open_browser: bool = False,
) -> int:
    """Start the zero-dependency Quasar web playground until Ctrl-C."""
    server = create_ui_server(backend_url=url, host=host, port=port, api_key=api_key)
    actual_port = server.server_address[1]
    ui_url = f"http://{host}:{actual_port}"
    print(f"[quasar ui] Playground running at {ui_url}  ->  backend {url}")
    print("[quasar ui] Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(ui_url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[quasar ui] Stopped.")
    finally:
        server.server_close()
    return 0
