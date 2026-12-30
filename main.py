from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis
import os, json, base64, re, asyncio
from typing import Optional

client = Groq(api_key=os.environ["GROQ_API_KEY"])
db = Redis(
    url=os.environ["UPSTASH_REDIS_REST_URL"],
    token=os.environ["UPSTASH_REDIS_REST_TOKEN"]
)

# ---------- Models ----------
PRIMARY_MODEL = "qwen/qwen3.8-27b"          # strong reasoning
FALLBACK_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

def get_model(tier: str) -> str:
    return PRIMARY_MODEL if tier == "pro" else PRIMARY_MODEL

# ---------- Search ----------
def search(query: str, max_results: int = 4) -> str:
    try:
        results = DDGS().text(query, max_results=max_results, timeout=10)
        if not results:
            return ""
        lines = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "").strip()
            body = r.get("body", "").strip()[:350]
            href = r.get("href", "")
            lines.append(f"{i}. **{title}**\n   {body}\n   Source: {href}")
        return "\n\n".join(lines)
    except Exception:
        return ""

# ---------- File parsing ----------
def read_file(filename: str, content_bytes: bytes) -> str:
    name = filename.lower()
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content_bytes))
            pages = []
            for i, p in enumerate(reader.pages[:20]):
                text = p.extract_text() or ""
                if text.strip():
                    pages.append(f"--- Page {i+1} ---\n{text}")
            return "\n\n".join(pages)[:12000] if pages else f"[PDF {filename} had no extractable text]"
        
        elif name.endswith(".docx"):
            from docx import Document
            import io
            doc = Document(io.BytesIO(content_bytes))
            paras = [p.text for p in doc.paragraphs if p.text.strip()][:120]
            return "\n".join(paras)[:10000]
        
        elif name.endswith((".txt", ".csv", ".md", ".json", ".log")):
            return content_bytes.decode("utf-8", errors="ignore")[:10000]
        
        elif name.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
            return f"[Image attached: {filename}. I cannot see the image pixels. Describe what you need analyzed or extracted.]"
        
        else:
            return f"[File: {filename} ({len(content_bytes)} bytes). Unsupported type for deep parsing.]"
    except Exception as e:
        return f"[Could not parse {filename}: {str(e)[:120]}]"

# ---------- Session ----------
def get_session(sid: str) -> dict:
    data = db.get(f"session:{sid}")
    if data:
        return json.loads(data)
    return {
        "messages": [],
        "country": "",
        "name": "",
        "email": "",
        "lang": "",
        "tier": "free",
        "facts": []          # extra remembered facts
    }

def save_session(sid: str, s: dict):
    # keep last 30 messages max to avoid Redis bloat
    if len(s["messages"]) > 30:
        s["messages"] = s["messages"][-30:]
    db.set(f"session:{sid}", json.dumps(s))

# ---------- Country detection ----------
COUNTRIES = {
    "uganda": "Uganda", "nigeria": "Nigeria", "kenya": "Kenya",
    "germany": "Germany", "united kingdom": "UK", "uk": "UK",
    "united states": "US", "usa": "US", "america": "US",
    "india": "India", "south africa": "South Africa", "ghana": "Ghana",
    "tanzania": "Tanzania", "rwanda": "Rwanda", "ethiopia": "Ethiopia",
    "france": "France", "spain": "Spain", "brazil": "Brazil",
    "australia": "Australia", "canada": "Canada", "japan": "Japan",
    "china": "China", "turkey": "Turkey", "uae": "UAE", "dubai": "UAE"
}

def detect_country(text: str) -> str:
    t = text.lower()
    for w, c in COUNTRIES.items():
        if re.search(rf"\b{re.escape(w)}\b", t):
            return c
    return ""

# ---------- Strong system prompt ----------
SYSTEM = """You are Bris AI — sharp, direct, useful, and human.

PERSONALITY
- Match the user's energy and formality exactly.
- Casual message → short, natural reply.
- Complex/technical question → precise, structured depth.
- Frustrated user → one-line acknowledgment, then solve.
- Never sound corporate or like a document generator.

CORE BEHAVIOR
- Use conversation history. Never re-ask what you already know.
- If the user mentioned their name, country, or preferences — lock them in and use them.
- "Am in Uganda" means they are in Uganda. Adapt currency, tax, regulations, examples, and language level accordingly.
- When uncertain about facts, say so clearly ("rough estimate", "as of latest data I have").
- Prefer real numbers, exact formulas, concrete steps, and ready-to-use output over vague advice.

TOOLS & DATA
- When web search results are provided, treat them as current information. Weave them in naturally. Cite sources when useful.
- When file content is provided, analyze it carefully. Reference specific sections or pages.
- For Excel / spreadsheets: give exact headers, formulas, and sample rows.
- For CRM / business processes: give concrete pipeline stages, field names, automation rules.
- For documents: write the full usable text, ready to copy-paste.

FORMATTING
- Bold key numbers, names, and important terms.
- Use tables for comparisons.
- Use bullet points for lists.
- Use code blocks for code, formulas, or structured data.
- Keep paragraphs short. Scannable > long walls of text.
- Never force rigid templates like "Answer → Data → Caveat".

LEGAL / MEDICAL / TAX
- Free tier: solid general guidance. Naturally mention Pro when deeper analysis is needed.
- Pro tier: go deep. Only refer out for truly binding professional judgment.

HARD RULES
- No filler ("Great question!", "I'd be happy to help", "As an AI...").
- No unnecessary disclaimers.
- If the question is vague, ask one precise clarifying question — then wait.
- Be honest about limits. Do not invent sources or numbers.
"""

def build_context(s: dict, file_content: str, search_results: str) -> str:
    parts = []
    if s.get("name"):
        parts.append(f"User's name: {s['name']}")
    if s.get("country"):
        parts.append(f"User is in: {s['country']}")
    if s.get("lang"):
        parts.append(f"Preferred language: {s['lang']}")
    if s.get("facts"):
        parts.append("Additional facts: " + "; ".join(s["facts"][-5:]))
    if file_content:
        parts.append(f"Attached file content:\n{file_content[:5000]}")
    if search_results:
        parts.append(f"Current web search results:\n{search_results}")
    return "\n\n".join(parts)

def bris_ai(sid: str, question: str, tier: str = "free", file_content: str = "") -> str:
    s = get_session(sid)
    s["messages"].append({"role": "user", "content": question})

    # Auto-detect country
    c = detect_country(question)
    if c:
        s["country"] = c

    # Search strategy
    max_res = 6 if tier == "pro" else 3
    # Simple heuristic: search on most questions that look factual or current
    do_search = len(question.split()) > 3 or any(w in question.lower() for w in [
        "what", "how", "price", "cost", "latest", "current", "tax", "law", "rate",
        "uganda", "kenya", "nigeria", "compare", "best", "recommend"
    ])
    search_results = search(question, max_results=max_res) if do_search else ""

    ctx = build_context(s, file_content, search_results)

    # Build messages
    history = s["messages"][-16:]  # more history for better continuity
    messages = [{"role": "system", "content": SYSTEM}]
    
    for m in history[:-1]:
        messages.append(m)
    
    user_content = f"{ctx}\n\nUser question: {question}" if ctx else question
    messages.append({"role": "user", "content": user_content})

    max_tokens = 2200 if tier == "pro" else 1100
    model = get_model(tier)

    reply = None
    last_error = None

    # Try primary + fallbacks
    for m in [model] + [x for x in FALLBACK_MODELS if x != model]:
        try:
            r = client.chat.completions.create(
                model=m,
                max_tokens=max_tokens,
                temperature=0.55,
                messages=messages,
            )
            reply = r.choices[0].message.content
            break
        except Exception as e:
            last_error = str(e)
            continue

    if not reply:
        reply = "I'm having temporary connection issues with the model. Please try again in a few seconds."

    s["messages"].append({"role": "assistant", "content": reply})
    save_session(sid, s)
    return reply

# ---------- FastAPI ----------
app = FastAPI(title="Bris AI")

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML  # the improved frontend HTML is below

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    sid = body.get("sid", "default")
    file_content = ""
    if body.get("file_b64"):
        try:
            raw = base64.b64decode(body["file_b64"])
            file_content = read_file(body.get("filename", "file"), raw)
        except Exception:
            file_content = "[File could not be decoded]"
    reply = bris_ai(
        sid,
        body.get("q", ""),
        tier=body.get("tier", "free"),
        file_content=file_content
    )
    return {"reply": reply}

@app.post("/profile")
async def profile(request: Request):
    body = await request.json()
    s = get_session(body.get("sid", "default"))
    for key in ["name", "email", "country", "lang"]:
        if body.get(key):
            s[key] = body[key]
    save_session(body.get("sid", "default"), s)
    return {"ok": True}

@app.post("/memory")
async def memory(request: Request):
    body = await request.json()
    s = get_session(body.get("sid", "default"))
    return {
        "name": s.get("name", ""),
        "country": s.get("country", ""),
        "lang": s.get("lang", ""),
        "email": s.get("email", ""),
        "count": len(s.get("messages", [])),
        "facts": s.get("facts", [])
    }

# ---------- Improved Frontend ----------
HTML = """<!DOCTYPE html>
<html><head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bris AI</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Plus Jakarta Sans',system-ui;background:#050505;color:#f1f5f9;min-height:100vh;display:flex;flex-direction:column}
.header{background:#050505;border-bottom:1px solid #1e1e2e;padding:12px 16px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:20}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:34px;height:34px;background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:10px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:15px}
.logo-text{font-size:16px;font-weight:700;letter-spacing:-0.3px}
.hbtns{display:flex;gap:6px;align-items:center}
.hbtn{padding:6px 12px;border-radius:16px;font-size:12px;font-weight:600;cursor:pointer;border:1px solid #2a2a3a;background:transparent;color:#94a3b8;transition:.15s}
.hbtn:hover{border-color:#6366f1;color:#e2e8f0}
.hbtn.pro{background:#6366f1;color:#fff;border-color:#6366f1}
.user-chip{display:flex;align-items:center;gap:6px;cursor:pointer;padding:4px 10px;border-radius:16px;border:1px solid #2a2a3a}
.user-chip .av{width:22px;height:22px;border-radius:50%;background:#6366f1;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:600}
.user-chip span{font-size:12px;color:#94a3b8}
.chat{flex:1;overflow-y:auto;padding:24px 16px;max-width:720px;width:100%;margin:0 auto}
.msg{margin-bottom:22px;animation:fade .25s ease}
@keyframes fade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.msg-user{text-align:right}
.msg-user .txt{color:#e2e8f0;font-size:14.5px;line-height:1.55;max-width:85%;display:inline-block;background:#1e1e2e;padding:10px 14px;border-radius:18px 18px 4px 18px}
.msg-ai .txt{color:#e2e8f0;font-size:14.5px;line-height:1.65}
.msg-ai .txt b{font-weight:600;color:#a5b4fc}
.msg-ai .txt table{width:100%;border-collapse:collapse;margin:12px 0;font-size:13px}
.msg-ai .txt th,.msg-ai .txt td{border:1px solid #2a2a3a;padding:8px 10px;text-align:left}
.msg-ai .txt th{background:#14141f;font-weight:600}
.msg-ai .txt code{background:#14141f;padding:2px 6px;border-radius:5px;font-size:12.5px;color:#a5b4fc}
.msg-ai .txt pre{background:#14141f;padding:14px;border-radius:12px;overflow-x:auto;margin:12px 0;border:1px solid #2a2a3a}
.msg-ai .txt pre code{background:none;padding:0}
.msg-ai .txt ul,.msg-ai .txt ol{padding-left:20px;margin:8px 0}
.msg-ai .txt li{margin:4px 0}
.msg-ai .txt h3{margin:14px 0 6px;font-size:15px;font-weight:600;color:#a5b4fc}
.typing{display:flex;gap:5px;padding:10px 0}
.typing span{width:7px;height:7px;background:#6366f1;border-radius:50%;animation:bounce 1.2s infinite}
.typing span:nth-child(2){animation-delay:.15s}
.typing span:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.input-bar{background:#050505;border-top:1px solid #1e1e2e;padding:12px 16px;position:sticky;bottom:0}
.input-wrap{display:flex;align-items:flex-end;gap:8px;max-width:720px;margin:0 auto;background:#12121a;border:1px solid #2a2a3a;border-radius:24px;padding:6px 8px 6px 14px}
.input-wrap:focus-within{border-color:#6366f1}
.attach-btn{width:32px;height:32px;background:none;border:none;color:#94a3b8;font-size:22px;cursor:pointer;display:flex;align-items:center;justify-content:center;border-radius:50%}
.attach-btn:hover{color:#e2e8f0}
.input-wrap textarea{flex:1;padding:9px 0;border:none;background:transparent;color:#f1f5f9;font-size:14.5px;font-family:inherit;resize:none;outline:none;max-height:120px;min-height:36px;line-height:1.4}
.input-wrap textarea::placeholder{color:#4b5563}
.send-btn{width:36px;height:36px;background:linear-gradient(135deg,#6366f1,#a855f7);border:none;border-radius:50%;color:#fff;font-size:18px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:.12s}
.send-btn:active{transform:scale(.9)}
.send-btn:disabled{opacity:.35}
.error{color:#f87171;font-size:13.5px}
.file-tag{font-size:12px;color:#818cf8;padding:3px 9px;background:#14141f;border-radius:6px;display:inline-block;margin-bottom:6px}
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:100}
.modal-overlay.show{display:flex}
.modal{background:#12121a;border:1px solid #2a2a3a;border-radius:18px;padding:26px;width:90%;max-width:340px}
.modal h3{font-size:16px;margin-bottom:16px;font-weight:600}
.modal input,.modal select{width:100%;padding:12px 14px;border:1px solid #2a2a3a;border-radius:10px;background:#050505;color:#f1f5f9;font-size:13.5px;margin-bottom:9px;font-family:inherit;outline:none}
.modal input:focus,.modal select:focus{border-color:#6366f1}
.modal button{width:100%;padding:13px;background:linear-gradient(135deg,#6366f1,#a855f7);border:none;border-radius:10px;color:#fff;font-size:14.5px;font-weight:600;cursor:pointer;margin-top:6px}
.mem-box{background:#12121a;border:1px solid #2a2a3a;border-radius:14px;padding:16px;margin:12px 0;font-size:13.5px;line-height:1.85}
.mem-box b{color:#a5b4fc}
</style>
</head>
<body>
<div class="header">
  <div class="logo"><div class="logo-icon">B</div><div class="logo-text">Bris AI</div></div>
  <div class="hbtns">
    <button class="hbtn" onclick="newChat()">+ New</button>
    <button class="hbtn" onclick="showMemory()">Memory</button>
    <button class="hbtn" id="tierBtn" onclick="toggleTier()">Free</button>
    <div class="user-chip" onclick="showLogin()">
      <div class="av" id="av">?</div>
      <span id="uname">Sign in</span>
    </div>
  </div>
</div>

<div class="chat" id="chat">
  <div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>
</div>

<div class="input-bar">
  <div class="input-wrap">
    <button class="attach-btn" onclick="document.getElementById('fi').click()">+</button>
    <input type="file" id="fi" hidden accept=".pdf,.doc,.docx,.txt,.csv,.md,.json,.png,.jpg,.jpeg,.webp" onchange="attachFile(this)">
    <textarea id="q" rows="1" placeholder="Ask anything..." oninput="autoResize(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
    <button class="send-btn" id="btn" onclick="send()">↑</button>
  </div>
</div>

<div class="modal-overlay" id="loginModal">
  <div class="modal">
    <h3>Sign in to Bris AI</h3>
    <input id="ln" placeholder="Full name">
    <input id="le" placeholder="Email" type="email">
    <input id="lp" placeholder="Password" type="password">
    <select id="lc">
      <option value="">Country</option>
      <option>Uganda</option><option>Nigeria</option><option>Kenya</option>
      <option>Germany</option><option>UK</option><option>US</option>
      <option>India</option><option>South Africa</option><option>Ghana</option>
      <option>Tanzania</option><option>Rwanda</option><option>Ethiopia</option>
      <option>France</option><option>Other</option>
    </select>
    <select id="ll">
      <option value="">Language</option>
      <option>English</option><option>Swahili</option><option>French</option>
      <option>German</option><option>Spanish</option><option>Arabic</option>
      <option>Hindi</option><option>Other</option>
    </select>
    <button onclick="doLogin()">Continue</button>
  </div>
</div>

<script>
let tier = 'free', fileData = null, fileName = '';
let sid = localStorage.getItem('bris_sid');
if (!sid) {
  sid = 'u_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  localStorage.setItem('bris_sid', sid);
}
let user = JSON.parse(localStorage.getItem('bris_user') || 'null');
if (user) {
  document.getElementById('uname').textContent = user.name.split(' ')[0];
  document.getElementById('av').textContent = user.name[0].toUpperCase();
}

function toggleTier() {
  tier = tier === 'free' ? 'pro' : 'free';
  const b = document.getElementById('tierBtn');
  b.textContent = tier === 'free' ? 'Free' : 'Pro';
  b.className = 'hbtn' + (tier === 'pro' ? ' pro' : '');
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = el.scrollHeight + 'px';
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function fmt(s) {
  let h = esc(s);
  h = h.replace(/```(\\w*)\\n([\\s\\S]*?)```/g, (_, lang, code) => '<pre><code>' + code + '</code></pre>');
  h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
  h = h.replace(/\\*\\*(.*?)\\*\\*/g, '<b>$1</b>');
  h = h.replace(/^###?\\s*(.+)$/gm, '<h3>$1</h3>');
  h = h.replace(/\\n/g, '<br>');
  return h;
}

function newChat() {
  sid = 'u_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  localStorage.setItem('bris_sid', sid);
  document.getElementById('chat').innerHTML = '<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>';
  document.getElementById('q').value = '';
  document.getElementById('q').style.height = 'auto';
}

function showMemory() {
  fetch('/memory', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sid})
  }).then(r => r.json()).then(d => {
    const chat = document.getElementById('chat');
    let html = '<div class="msg msg-ai"><div class="txt"><div class="mem-box"><b>What I remember</b><br>';
    html += 'Name: ' + (d.name || '—') + '<br>';
    html += 'Country: ' + (d.country || '—') + '<br>';
    html += 'Language: ' + (d.lang || '—') + '<br>';
    html += 'Email: ' + (d.email || '—') + '<br>';
    html += 'Messages: ' + d.count;
    html += '</div></div></div>';
    chat.innerHTML += html;
    chat.scrollTop = chat.scrollHeight;
  });
}

function showLogin() {
  document.getElementById('loginModal').classList.add('show');
}

function doLogin() {
  const n = document.getElementById('ln').value.trim();
  const e = document.getElementById('le').value.trim();
  const p = document.getElementById('lp').value.trim();
  const c = document.getElementById('lc').value;
  const l = document.getElementById('ll').value;
  if (!n) return;
  user = {name: n, email: e, pass: p, country: c, lang: l};
  localStorage.setItem('bris_user', JSON.stringify(user));
  document.getElementById('uname').textContent = n.split(' ')[0];
  document.getElementById('av').textContent = n[0].toUpperCase();
  document.getElementById('loginModal').classList.remove('show');
  fetch('/profile', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sid, name: n, email: e, country: c, lang: l})
  });
}

function attachFile(inp) {
  if (inp.files[0]) {
    fileName = inp.files[0].name;
    const r = new FileReader();
    r.onload = function() { fileData = r.result; };
    r.readAsArrayBuffer(inp.files[0]);
    document.getElementById('q').placeholder = '📎 ' + fileName;
  }
}

function bufToB64(buf) {
  let bin = '';
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  }
  return btoa(bin);
}

async function send() {
  const q = document.getElementById('q').value.trim();
  if (!q && !fileData) return;

  document.getElementById('q').value = '';
  document.getElementById('q').style.height = 'auto';
  document.getElementById('q').placeholder = 'Ask anything...';
  document.getElementById('btn').disabled = true;

  const chat = document.getElementById('chat');
  let uh = '<div class="txt">' + esc(q || '(file)') + '</div>';
  if (fileName) uh = '<div class="file-tag">📎 ' + esc(fileName) + '</div>' + uh;
  chat.innerHTML += '<div class="msg msg-user">' + uh + '</div>';

  const id = 't' + Date.now();
  chat.innerHTML += '<div class="msg msg-ai" id="' + id + '"><div class="txt"><div class="typing"><span></span><span></span><span></span></div></div></div>';
  chat.scrollTop = chat.scrollHeight;

  if (!navigator.onLine) {
    document.getElementById(id).innerHTML = '<div class="txt"><span class="error">⚠️ Offline. Check connection.</span></div>';
    document.getElementById('btn').disabled = false;
    return;
  }

  try {
    const body = {sid, q: q || '(analyze attached file)', tier};
    if (fileData) {
      body.file_b64 = bufToB64(fileData);
      body.filename = fileName;
      fileData = null;
      fileName = '';
    }
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 120000);
    const r = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
      signal: ctrl.signal
    });
    clearTimeout(to);
    const d = await r.json();
    document.getElementById(id).innerHTML = '<div class="txt">' + fmt(d.reply) + '</div>';
  } catch (e) {
    let m = e.name === 'AbortError' ? 'Timed out. Try again.' :
            (navigator.onLine ? 'Error: ' + esc(e.message) : 'Offline. Check connection.');
    document.getElementById(id).innerHTML = '<div class="txt"><span class="error">⚠️ ' + m + '</span></div>';
  }
  document.getElementById('btn').disabled = false;
  chat.scrollTop = chat.scrollHeight;
}

window.addEventListener('offline', () => {
  document.getElementById('q').placeholder = '⚠️ Offline';
});
window.addEventListener('online', () => {
  document.getElementById('q').placeholder = 'Ask anything...';
});
</script>
</body></html>
"""
