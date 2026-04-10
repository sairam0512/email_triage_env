"""
server/app.py — Email Triage Environment FastAPI Server
========================================================
Endpoints
  GET  /health    — liveness probe
  POST /reset     — reset episode ({"task_id": "easy|medium|hard"})
  POST /step      — submit action, get reward + observation
  GET  /state     — current episode state
  GET  /schema    — action + observation JSON schemas
  GET  /metadata  — environment metadata
  GET  /web       — interactive UI (WebSocket + HTTP + Info tabs)
  WS   /ws        — persistent WebSocket session
  GET  /docs      — Swagger / OpenAPI
  GET  /          — redirect to /web

FIX: All POST endpoints use raw Request + manual JSON parsing — this
completely eliminates FastAPI's automatic 422 validation errors.
"""

import os
import sys
import json
import textwrap
from typing import Optional, Any

# ── Path fixups: works locally (uvicorn server.app:app) and in Docker (/app) ──
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                       # server/ — finds email_triage_env_environment.py
sys.path.insert(0, os.path.join(_HERE, ".."))   # project root — finds models.py, client.py

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse, HTMLResponse, RedirectResponse
from fastapi.exceptions import RequestValidationError

from email_triage_env_environment import EmailTriageEnvironment
from models import EmailTriageAction, EmailTriageObservation

# ── Config ─────────────────────────────────────────────────────────────────
TASK_ID      = os.getenv("TASK_ID",        "easy")
HOST         = os.getenv("HOST",           "0.0.0.0")
PORT         = int(os.getenv("PORT",       "8000"))
WORKERS      = int(os.getenv("WORKERS",    "1"))
HF_TOKEN     = os.getenv("HF_TOKEN")        or os.getenv("API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL",    "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",      "Qwen/Qwen2.5-72B-Instruct")

# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Email Triage Environment",
    description=(
        "OpenEnv-compliant environment where agents triage emails: "
        "classify urgency, route to departments, extract action items, draft replies."
    ),
    version="1.0.0",
)

_env = EmailTriageEnvironment(task_id=TASK_ID)

VALID_URGENCY    = {"urgent", "normal", "low"}
VALID_DEPARTMENT = {"billing", "technical", "sales", "hr", "legal", "other"}


# ── Suppress FastAPI's default 422 handler ─────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed",
            "hint":  "POST /step expects: {\"action\": {\"urgency\": \"urgent\", \"department\": \"technical\"}}",
        },
    )


# ── Helpers ────────────────────────────────────────────────────────────────
async def _parse_body(request: Request) -> tuple[Optional[dict], Optional[JSONResponse]]:
    """Read raw bytes and parse as JSON. Never raises."""
    try:
        raw = await request.body()
        if not raw:
            return {}, None
        body = json.loads(raw)
        if not isinstance(body, dict):
            return None, JSONResponse(status_code=400, content={"error": "Body must be a JSON object"})
        return body, None
    except json.JSONDecodeError as e:
        return None, JSONResponse(status_code=400, content={"error": f"Invalid JSON: {e}"})


def _build_action(urgency, department, action_items, reply_draft
                  ) -> tuple[Optional[EmailTriageAction], Optional[JSONResponse]]:
    errors = []
    if urgency is None:
        errors.append("urgency is required: urgent | normal | low")
    elif urgency not in VALID_URGENCY:
        errors.append(f"urgency '{urgency}' invalid — must be: urgent | normal | low")
    if department is None:
        errors.append("department is required: billing | technical | sales | hr | legal | other")
    elif department not in VALID_DEPARTMENT:
        errors.append(f"department '{department}' invalid — must be: billing | technical | sales | hr | legal | other")
    if errors:
        return None, JSONResponse(
            status_code=422,
            content={
                "error":   "Action validation failed",
                "details": errors,
                "example": {"action": {"urgency": "urgent", "department": "technical"}},
            },
        )
    return EmailTriageAction(
        urgency=urgency,
        department=department,
        action_items=action_items if isinstance(action_items, list) else None,
        reply_draft=str(reply_draft) if reply_draft else None,
    ), None


# ══════════════════════════════════════════════════════════════════════════
# HTTP Routes
# ══════════════════════════════════════════════════════════════════════════

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/web")


@app.get("/health", summary="Liveness probe")
def health():
    return {"status": "healthy", "task_id": _env.task_id, "model": MODEL_NAME}


@app.get("/schema", summary="Action + Observation JSON schemas")
def schema():
    return {
        "action": {
            "type": "object", "required": ["urgency", "department"],
            "properties": {
                "urgency":      {"type": "string", "enum": ["urgent", "normal", "low"]},
                "department":   {"type": "string", "enum": ["billing", "technical", "sales", "hr", "legal", "other"]},
                "action_items": {"type": "array",  "items": {"type": "string"}, "nullable": True},
                "reply_draft":  {"type": "string", "nullable": True},
            },
        },
        "observation": {
            "type": "object",
            "required": ["email_subject", "email_body", "sender", "task_instruction", "step_number"],
            "properties": {
                "email_subject":    {"type": "string"},
                "email_body":       {"type": "string"},
                "sender":           {"type": "string"},
                "task_instruction": {"type": "string"},
                "step_number":      {"type": "integer"},
                "feedback":         {"type": "string", "nullable": True},
            },
        },
    }


@app.get("/metadata", summary="Environment metadata")
def metadata():
    return {
        "name": "email-triage-env", "version": "1.0.0",
        "description": "AI email triage: classify urgency, route, extract items, draft replies.",
        "tags": ["openenv", "email", "nlp", "triage", "real-world"],
        "tasks": [
            {"id": "easy",   "difficulty": "easy",   "reward_range": [0.0, 1.0]},
            {"id": "medium", "difficulty": "medium",  "reward_range": [0.0, 1.0]},
            {"id": "hard",   "difficulty": "hard",    "reward_range": [0.0, 1.0]},
        ],
        "baseline_scores": {"Qwen/Qwen2.5-72B-Instruct": {"easy": 0.85, "medium": 0.72, "hard": 0.58}},
    }


@app.post(
    "/reset",
    summary="Reset the environment",
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string", "enum": ["easy", "medium", "hard"], "default": "easy"}
                        },
                    },
                    "example": {"task_id": "easy"},
                }
            }
        }
    },
)
async def reset_env(request: Request):
    """Reset episode. Optionally specify task_id: easy | medium | hard."""
    global _env
    body, err = await _parse_body(request)
    if err:
        return err
    task_id = body.get("task_id", TASK_ID)
    if task_id not in ("easy", "medium", "hard"):
        return JSONResponse(status_code=422, content={"error": f"Invalid task_id '{task_id}'. Choose: easy | medium | hard"})
    if task_id != _env.task_id:
        _env = EmailTriageEnvironment(task_id=task_id)
    obs = _env.reset()
    return {"observation": obs.model_dump(), "done": False, "reward": 0.0, "info": {"task_id": task_id}}


@app.post(
    "/step",
    summary="Execute one action",
    description=(
        "Submit a triage action. Nested form (preferred):\n\n"
        "```json\n{\"action\": {\"urgency\": \"urgent\", \"department\": \"technical\"}}\n```\n\n"
        "Flat form also accepted:\n\n"
        "```json\n{\"urgency\": \"urgent\", \"department\": \"technical\"}\n```"
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "object",
                                "required": ["urgency", "department"],
                                "properties": {
                                    "urgency":      {"type": "string", "enum": ["urgent", "normal", "low"]},
                                    "department":   {"type": "string", "enum": ["billing", "technical", "sales", "hr", "legal", "other"]},
                                    "action_items": {"type": "array", "items": {"type": "string"}},
                                    "reply_draft":  {"type": "string"},
                                },
                            }
                        },
                    },
                    "examples": {
                        "nested": {
                            "summary": "Nested (preferred)",
                            "value": {"action": {"urgency": "urgent", "department": "technical", "action_items": ["Investigate outage"], "reply_draft": None}},
                        },
                        "flat": {
                            "summary": "Flat form",
                            "value": {"urgency": "normal", "department": "billing", "action_items": ["Review invoice"], "reply_draft": "Dear Sarah, we are reviewing your invoice."},
                        },
                    },
                }
            },
        }
    },
)
async def step_env(request: Request):
    """Execute one triage action and receive reward + next observation."""
    body, err = await _parse_body(request)
    if err:
        return err

    # Support both nested {"action": {...}} and flat {"urgency": ..., "department": ...}
    if "action" in body and isinstance(body["action"], dict):
        d = body["action"]
    else:
        d = body

    action, err = _build_action(
        urgency=d.get("urgency"),
        department=d.get("department"),
        action_items=d.get("action_items"),
        reply_draft=d.get("reply_draft"),
    )
    if err:
        return err

    result = _env.step(action)
    return {
        "observation": result.observation.model_dump(),
        "reward":      result.reward,
        "done":        result.done,
        "info":        result.info,
    }


@app.get("/state", summary="Current episode state")
def state_env():
    return _env.state().model_dump()


# ══════════════════════════════════════════════════════════════════════════
# Web UI  — three tabs: WebSocket | HTTP REST | Info
# ══════════════════════════════════════════════════════════════════════════

WEB_UI_HTML = textwrap.dedent("""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>📧 Email Triage Environment</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --accent:#38bdf8;
          --green:#4ade80; --red:#f87171; --yellow:#fbbf24; --text:#e2e8f0; --muted:#94a3b8; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family: system-ui, sans-serif; background:var(--bg); color:var(--text);
         min-height:100vh; padding:20px; }
  h1 { font-size:1.5rem; margin-bottom:4px; color:var(--accent); }
  .subtitle { color:var(--muted); font-size:.85rem; margin-bottom:20px; }

  /* Tabs */
  .tabs { display:flex; gap:4px; margin-bottom:20px; border-bottom:1px solid var(--border); }
  .tab  { padding:8px 18px; cursor:pointer; border-radius:6px 6px 0 0; font-size:.9rem;
           background:transparent; color:var(--muted); border:none; transition:all .2s; }
  .tab.active { background:var(--card); color:var(--accent); border:1px solid var(--border);
                border-bottom:1px solid var(--card); margin-bottom:-1px; }
  .tab-content { display:none; }
  .tab-content.active { display:block; }

  /* Cards */
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px;
          padding:18px; margin-bottom:16px; }
  label { display:block; font-size:.8rem; color:var(--muted); margin-bottom:6px; text-transform:uppercase; letter-spacing:.05em; }
  select, textarea { width:100%; background:#0f172a; color:var(--text); border:1px solid var(--border);
                     border-radius:6px; padding:8px; font-size:.9rem; }
  textarea { resize:vertical; min-height:70px; font-family:inherit; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:12px; }

  /* Buttons */
  button { cursor:pointer; border:none; border-radius:6px; padding:9px 18px; font-size:.9rem;
           font-weight:600; transition:opacity .2s; }
  button:hover { opacity:.85; }
  .btn-reset  { background:#0ea5e9; color:#fff; }
  .btn-step   { background:#10b981; color:#fff; }
  .btn-state  { background:#8b5cf6; color:#fff; }
  .btn-schema { background:#f59e0b; color:#fff; }
  .btn-row    { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }

  /* Email display */
  .email-box { background:#0a0f1e; border:1px solid var(--border); border-radius:6px;
               padding:12px; font-family:monospace; font-size:.82rem; white-space:pre-wrap;
               color:#a5f3fc; max-height:180px; overflow-y:auto; }

  /* Reward bar */
  .reward-wrap { display:flex; align-items:center; gap:12px; margin-top:10px; }
  .reward-bar  { flex:1; background:#0f172a; border-radius:99px; height:14px; overflow:hidden; }
  .reward-fill { height:100%; background:linear-gradient(90deg,#0ea5e9,#10b981);
                 width:0%; transition:width .5s ease; border-radius:99px; }
  .reward-lbl  { font-size:.85rem; color:var(--accent); min-width:100px; text-align:right; }

  /* Log */
  pre { background:#0a0f1e; border:1px solid var(--border); border-radius:6px; padding:12px;
        font-size:.78rem; white-space:pre-wrap; color:#94a3b8; max-height:240px; overflow-y:auto; }

  /* Status pills */
  .pill { display:inline-block; padding:3px 10px; border-radius:99px; font-size:.75rem;
          font-weight:600; margin-left:8px; }
  .ws-on  { background:#14532d; color:var(--green); }
  .ws-off { background:#450a0a; color:var(--red); }

  /* Badge */
  .badge { display:inline-block; padding:2px 8px; border-radius:4px; font-size:.75rem; font-weight:700; margin-left:6px; }
  .badge-easy   { background:#052e16; color:#4ade80; }
  .badge-medium { background:#451a03; color:#fbbf24; }
  .badge-hard   { background:#450a0a; color:#f87171; }

  /* Info table */
  table { width:100%; border-collapse:collapse; font-size:.85rem; }
  th { text-align:left; padding:6px 8px; color:var(--muted); border-bottom:1px solid var(--border); }
  .method-http { background:#1e3a5f; color:#7dd3fc; padding:2px 8px; border-radius:4px; font-size:.75rem; font-weight:700; }
  .method-ws   { background:#1a2e1a; color:#4ade80; padding:2px 8px; border-radius:4px; font-size:.75rem; font-weight:700; }
</style>
</head>
<body>
<h1>📧 Email Triage Environment</h1>
<p class="subtitle">OpenEnv-compliant · 3 tasks · Reward 0.0–1.0</p>

<div class="tabs">
  <button class="tab active" onclick="switchTab('ws',this)">⚡ WebSocket</button>
  <button class="tab"        onclick="switchTab('http',this)">🌐 HTTP REST</button>
  <button class="tab"        onclick="switchTab('info',this); loadInfo()">ℹ️ API Info</button>
</div>

<!-- ═══════ WEBSOCKET TAB ═══════ -->
<div id="tab-ws" class="tab-content active">
  <div class="card">
    <div style="display:flex;align-items:center;margin-bottom:12px">
      <span style="font-weight:700">WebSocket</span>
      <span id="ws-badge" class="pill ws-off">WS ✗</span>
    </div>
    <div style="margin-bottom:12px">
      <label>Task</label>
      <select id="ws-task">
        <option value="easy">easy — Urgency + Department</option>
        <option value="medium">medium — + Action Items</option>
        <option value="hard">hard — + Reply Draft</option>
      </select>
    </div>
    <div class="btn-row">
      <button class="btn-reset"  onclick="wsReset()">↺ Reset</button>
      <button class="btn-state"  onclick="wsState()">📊 State</button>
      <button class="btn-schema" onclick="wsSchema()">🗂 Schema</button>
    </div>
  </div>

  <div class="card" id="ws-email-card" style="display:none">
    <label>Email — Task: <span id="ws-task-badge"></span></label>
    <div class="email-box" id="ws-email"></div>
    <p style="margin-top:8px;font-size:.8rem;color:#7dd3fc" id="ws-instruction"></p>
  </div>

  <div class="card">
    <label>Submit Action</label>
    <div class="row">
      <div>
        <label>Urgency *</label>
        <select id="ws-urgency">
          <option value="urgent">urgent</option>
          <option value="normal" selected>normal</option>
          <option value="low">low</option>
        </select>
      </div>
      <div>
        <label>Department *</label>
        <select id="ws-department">
          <option>billing</option><option>technical</option><option>sales</option>
          <option>hr</option><option>legal</option><option>other</option>
        </select>
      </div>
    </div>
    <div style="margin-bottom:12px">
      <label>Action Items (one per line)</label>
      <textarea id="ws-items" placeholder="Investigate server downtime&#10;Escalate to on-call"></textarea>
    </div>
    <div style="margin-bottom:12px">
      <label>Reply Draft</label>
      <textarea id="ws-reply" placeholder="Dear Alex, thank you for reaching out..."></textarea>
    </div>
    <button class="btn-step" onclick="wsStep()">▶ Step</button>
  </div>

  <div class="card" id="ws-reward-card" style="display:none">
    <label>Reward</label>
    <div class="reward-wrap">
      <div class="reward-bar"><div class="reward-fill" id="ws-reward-fill"></div></div>
      <div class="reward-lbl" id="ws-reward-lbl">—</div>
    </div>
  </div>

  <div class="card">
    <label>Response Log</label>
    <pre id="ws-log">— Press ↺ Reset to start an episode —</pre>
  </div>
</div>

<!-- ═══════ HTTP REST TAB ═══════ -->
<div id="tab-http" class="tab-content">
  <div class="card">
    <label style="margin-bottom:10px;font-size:.9rem;color:var(--text)">HTTP REST Endpoints</label>
    <div style="margin-bottom:12px">
      <label>Task</label>
      <select id="http-task">
        <option value="easy">easy — Urgency + Department</option>
        <option value="medium">medium — + Action Items</option>
        <option value="hard">hard — + Reply Draft</option>
      </select>
    </div>
    <div class="btn-row">
      <button class="btn-reset" onclick="httpReset()">↺ POST /reset</button>
      <button class="btn-state" onclick="httpState()">📊 GET /state</button>
    </div>
  </div>

  <div class="card" id="http-email-card" style="display:none">
    <label>Email — Task: <span id="http-task-badge"></span></label>
    <div class="email-box" id="http-email"></div>
    <p style="margin-top:8px;font-size:.8rem;color:#7dd3fc" id="http-instruction"></p>
  </div>

  <div class="card">
    <label>Submit Action — POST /step</label>
    <div class="row">
      <div>
        <label>Urgency *</label>
        <select id="http-urgency">
          <option value="urgent">urgent</option>
          <option value="normal" selected>normal</option>
          <option value="low">low</option>
        </select>
      </div>
      <div>
        <label>Department *</label>
        <select id="http-department">
          <option>billing</option><option>technical</option><option>sales</option>
          <option>hr</option><option>legal</option><option>other</option>
        </select>
      </div>
    </div>
    <div style="margin-bottom:12px">
      <label>Action Items (one per line)</label>
      <textarea id="http-items" placeholder="Investigate server downtime&#10;Escalate to on-call"></textarea>
    </div>
    <div style="margin-bottom:12px">
      <label>Reply Draft</label>
      <textarea id="http-reply" placeholder="Dear Alex, thank you for reaching out..."></textarea>
    </div>
    <button class="btn-step" onclick="httpStep()">▶ POST /step</button>
  </div>

  <div class="card" id="http-reward-card" style="display:none">
    <label>Reward</label>
    <div class="reward-wrap">
      <div class="reward-bar"><div class="reward-fill" id="http-reward-fill"></div></div>
      <div class="reward-lbl" id="http-reward-lbl">—</div>
    </div>
  </div>

  <div class="card">
    <label>Response Log</label>
    <pre id="http-log">— Press ↺ POST /reset to start an episode —</pre>
  </div>
</div>

<!-- ═══════ INFO TAB ═══════ -->
<div id="tab-info" class="tab-content">
  <div class="card">
    <label style="margin-bottom:10px">All Endpoints</label>
    <table>
      <thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
      <tbody id="endpoint-table"></tbody>
    </table>
  </div>
  <div class="card">
    <label>Action Schema (JSON)</label>
    <pre id="info-schema">Loading...</pre>
  </div>
  <div class="card">
    <label>curl Examples</label>
    <pre id="info-curl"></pre>
  </div>
</div>

<script>
const BASE = window.location.origin;

// ── Tabs ────────────────────────────────────────────────────────────────
function switchTab(name, btn) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

// ── Helpers ──────────────────────────────────────────────────────────────
function setReward(fillId, lblId, cardId, r) {
  document.getElementById(cardId).style.display = 'block';
  const pct = Math.min(Math.max(r * 100, 0), 100).toFixed(1);
  document.getElementById(fillId).style.width = pct + '%';
  document.getElementById(lblId).textContent = 'Score: ' + r.toFixed(3) + ' (' + pct + '%)';
}
function showEmail(emailId, instrId, cardId, badgeId, obs, task) {
  document.getElementById(cardId).style.display = 'block';
  const badge = document.getElementById(badgeId);
  badge.className = 'badge badge-' + task;
  badge.textContent = task.toUpperCase();
  document.getElementById(emailId).textContent =
    'From: ' + obs.sender + '\\nSubject: ' + obs.email_subject + '\\n\\n' + obs.email_body;
  document.getElementById(instrId).textContent = '💡 ' + (obs.task_instruction || '');
}

// ── WebSocket ────────────────────────────────────────────────────────────
let ws = null, wsReady = false;
function wsLog(obj) { document.getElementById('ws-log').textContent = JSON.stringify(obj, null, 2); }

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(proto + '://' + location.host + '/ws');
  ws.onopen  = () => {
    wsReady = true;
    document.getElementById('ws-badge').className = 'pill ws-on';
    document.getElementById('ws-badge').textContent = 'WS ✓';
  };
  ws.onclose = () => {
    wsReady = false;
    document.getElementById('ws-badge').className = 'pill ws-off';
    document.getElementById('ws-badge').textContent = 'WS ✗';
    setTimeout(connectWS, 3000);
  };
  ws.onmessage = (e) => {
    const d = JSON.parse(e.data);
    wsLog(d);
    if (d.observation) showEmail('ws-email','ws-instruction','ws-email-card','ws-task-badge',
                                  d.observation, document.getElementById('ws-task').value);
    if (d.reward !== undefined) setReward('ws-reward-fill','ws-reward-lbl','ws-reward-card', d.reward);
  };
}
connectWS();

function wsReset() {
  if (!wsReady) { wsLog({error:'WebSocket not connected'}); return; }
  ws.send(JSON.stringify({ command:'reset', task_id: document.getElementById('ws-task').value }));
}
function wsState()  { if (wsReady) ws.send(JSON.stringify({command:'state'})); }
function wsSchema() { if (wsReady) ws.send(JSON.stringify({command:'schema'})); }
function wsStep() {
  if (!wsReady) { wsLog({error:'WebSocket not connected'}); return; }
  const items = document.getElementById('ws-items').value.split('\\n').map(s=>s.trim()).filter(Boolean);
  ws.send(JSON.stringify({
    command:'step',
    action:{
      urgency:    document.getElementById('ws-urgency').value,
      department: document.getElementById('ws-department').value,
      action_items: items.length ? items : null,
      reply_draft:  document.getElementById('ws-reply').value.trim() || null,
    }
  }));
}

// ── HTTP REST ─────────────────────────────────────────────────────────────
function httpLog(obj) { document.getElementById('http-log').textContent = JSON.stringify(obj, null, 2); }

async function httpPost(path, body) {
  const r = await fetch(BASE + path, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  });
  return r.json();
}

async function httpReset() {
  const task = document.getElementById('http-task').value;
  const d = await httpPost('/reset', {task_id: task});
  httpLog(d);
  if (d.observation) showEmail('http-email','http-instruction','http-email-card','http-task-badge',
                                d.observation, task);
}
async function httpState() {
  const d = await (await fetch(BASE + '/state')).json();
  httpLog(d);
}
async function httpStep() {
  const items = document.getElementById('http-items').value.split('\\n').map(s=>s.trim()).filter(Boolean);
  const d = await httpPost('/step', {
    action:{
      urgency:    document.getElementById('http-urgency').value,
      department: document.getElementById('http-department').value,
      action_items: items.length ? items : null,
      reply_draft:  document.getElementById('http-reply').value.trim() || null,
    }
  });
  httpLog(d);
  if (d.observation) showEmail('http-email','http-instruction','http-email-card','http-task-badge',
                                d.observation, document.getElementById('http-task').value);
  if (d.reward !== undefined) setReward('http-reward-fill','http-reward-lbl','http-reward-card', d.reward);
}

// ── Info ──────────────────────────────────────────────────────────────────
async function loadInfo() {
  const endpoints = [
    ['WS',   '/ws',       'Persistent WebSocket session'],
    ['GET',  '/health',   'Liveness probe'],
    ['POST', '/reset',    'Reset environment, get initial observation'],
    ['POST', '/step',     'Submit action, get reward + observation'],
    ['GET',  '/state',    'Current episode state'],
    ['GET',  '/schema',   'Action + observation JSON schemas'],
    ['GET',  '/metadata', 'Environment metadata'],
    ['GET',  '/docs',     'Swagger UI / OpenAPI docs'],
    ['GET',  '/web',      'This interactive UI'],
  ];
  document.getElementById('endpoint-table').innerHTML = endpoints.map(([m, p, d]) =>
    `<tr style="border-top:1px solid #334155">
      <td style="padding:6px 8px"><span class="${m==='WS'?'method-ws':'method-http'}">${m}</span></td>
      <td style="padding:6px 8px;font-family:monospace;color:#67e8f9">${p}</td>
      <td style="padding:6px 8px;color:#cbd5e1">${d}</td>
    </tr>`
  ).join('');
  try {
    const s = await (await fetch(BASE+'/schema')).json();
    document.getElementById('info-schema').textContent = JSON.stringify(s.action, null, 2);
  } catch {}
  document.getElementById('info-curl').textContent = [
    '# Health',
    'curl ' + BASE + '/health',
    '',
    '# Reset (easy task)',
    "curl -X POST " + BASE + "/reset -H 'Content-Type: application/json' -d '{\"task_id\": \"easy\"}'",
    '',
    '# Step',
    "curl -X POST " + BASE + "/step \\",
    "  -H 'Content-Type: application/json' \\",
    "  -d '{\"action\": {\"urgency\": \"urgent\", \"department\": \"technical\"}}'",
    '',
    '# Hard task step',
    "curl -X POST " + BASE + "/step \\",
    "  -H 'Content-Type: application/json' \\",
    "  -d '{\"action\": {\"urgency\": \"normal\", \"department\": \"sales\", \"action_items\": [\"Respond by April 20\"], \"reply_draft\": \"Dear Jordan, we are interested in your proposal.\"}}'",
  ].join('\\n');
}
</script>
</body>
</html>
""").strip()


@app.get("/web", response_class=HTMLResponse, include_in_schema=False)
def web_ui():
    return HTMLResponse(content=WEB_UI_HTML)


# ── WebSocket ──────────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    global _env
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"error": "Invalid JSON"}))
                continue

            cmd = msg.get("command")

            if cmd == "reset":
                task_id = msg.get("task_id", TASK_ID)
                if task_id not in ("easy", "medium", "hard"):
                    await websocket.send_text(json.dumps({"error": "Invalid task_id"}))
                    continue
                if task_id != _env.task_id:
                    _env = EmailTriageEnvironment(task_id=task_id)
                obs = _env.reset()
                await websocket.send_text(json.dumps({
                    "observation": obs.model_dump(), "done": False, "reward": 0.0,
                    "info": {"task_id": task_id},
                }))

            elif cmd == "step":
                d = msg.get("action", {})
                if not isinstance(d, dict):
                    await websocket.send_text(json.dumps({"error": "action must be a JSON object"}))
                    continue
                action, err = _build_action(
                    urgency=d.get("urgency"), department=d.get("department"),
                    action_items=d.get("action_items"), reply_draft=d.get("reply_draft"),
                )
                if err:
                    # err.body is bytes — decode to string before json.loads
                    await websocket.send_text(json.loads(err.body.decode()))
                    continue
                result = _env.step(action)
                await websocket.send_text(json.dumps({
                    "observation": result.observation.model_dump(),
                    "reward": result.reward, "done": result.done, "info": result.info,
                }))

            elif cmd == "state":
                await websocket.send_text(json.dumps(_env.state().model_dump()))
            elif cmd == "schema":
                await websocket.send_text(json.dumps(schema()))
            elif cmd == "metadata":
                await websocket.send_text(json.dumps(metadata()))
            else:
                await websocket.send_text(json.dumps(
                    {"error": f"Unknown command {cmd!r}. Use: reset | step | state | schema | metadata"}
                ))

    except WebSocketDisconnect:
        pass


def main():
    import uvicorn
    uvicorn.run("app:app", host=HOST, port=PORT, workers=WORKERS, reload=False)


if __name__ == "__main__":
    main()