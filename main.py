import sys, os, json, base64, re, datetime
from io import BytesIO
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis

print("Bris AI starting...", flush=True)

client = Groq(api_key=os.environ["GROQ_API_KEY"])
db = Redis(
    url=os.environ["UPSTASH_REDIS_REST_URL"],
    token=os.environ["UPSTASH_REDIS_REST_TOKEN"]
)

PRIMARY = "qwen/qwen3.8-27b"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FALLBACK = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
TODAY = datetime.date.today().strftime("%B %d, %Y")


def search(q, n=4):
    try:
        r = DDGS().text(q, max_results=n, timeout=10)
        if not r:
            return ""
        return "\n".join(
            f"{i}. {x.get('title', '')} - {x.get('body', '')[:250]}"
            for i, x in enumerate(r, 1)
        )
    except Exception:
        return ""


def read_file(fn, raw):
    n = fn.lower()
    try:
        if n.endswith(".pdf"):
            from pypdf import PdfReader
            rd = PdfReader(BytesIO(raw))
            return "\n".join(
                f"P{i+1}: {p.extract_text() or ''}"
                for i, p in enumerate(rd.pages[:20])
            )[:12000]
        elif n.endswith(".docx"):
            from docx import Document
            d = Document(BytesIO(raw))
            return "\n".join(
                p.text for p in d.paragraphs[:120] if p.text.strip()
            )[:10000]
        elif n.endswith((".txt", ".csv", ".md", ".json")):
            return raw.decode("utf-8", errors="ignore")[:10000]
        return f"[Attached file: {fn}]"
    except Exception:
        return ""


def get_s(sid):
    d = db.get(f"session:{sid}")
    s = json.loads(d) if d else {
        "messages": [],
        "country": "",
        "name": "",
        "email": "",
        "lang": "English",
        "project": ""
    }
    s["sid"] = sid
    return s


def save_s(sid, s):
    if len(s["messages"]) > 50:
        s["messages"] = s["messages"][-50:]
    db.set(f"session:{sid}", json.dumps(s))


def get_mem(sid, pool="shared"):
    d = db.get(f"mem:{sid}:{pool}")
    return json.loads(d) if d else []


def save_mem(sid, pool, entries):
    db.set(f"mem:{sid}:{pool}", json.dumps(entries))


BLOCKED = {"government_id", "criminal_record", "passport", "ssn", "national_id"}
SENSITIVE = {"religion", "politics", "political_view", "sexuality"}


def extract_facts(sid, question, reply):
    try:
        r = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            max_tokens=200,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f'Current date: {TODAY}. Extract 0-3 salient user facts from this exchange. '
                        'Return JSON array of {"fact":"...","cat":"...","w":1-5}. '
                        'Categories: role, preference, project, location, format, other. '
                        'Never extract IDs, passwords, politics, or religion. If none, return [].'
                    )
                },
                {"role": "user", "content": f"Q: {question[:500]}\nA: {reply[:500]}"}
            ]
        )
        txt = r.choices[0].message.content.strip()
        if txt.startswith("["):
            facts = json.loads(txt)
            safe = []
            for f in facts:
                cat = f.get("cat", "other").lower()
                if cat in BLOCKED or cat in SENSITIVE:
                    continue
                if f.get("fact"):
                    safe.append({
                        "fact": f["fact"],
                        "cat": cat,
                        "w": f.get("w", 3),
                        "ts": TODAY
                    })
            if safe:
                s = get_s(sid)
                pool = f"proj:{s['project']}" if s.get("project") else "shared"
                cur = get_mem(sid, pool)
                for sf in safe:
                    if not any(sf["fact"].lower() in e["fact"].lower() for e in cur):
                        cur.append(sf)
                save_mem(sid, pool, cur[-30:])
    except Exception:
        pass


COUNTRIES = {
    "uganda": "Uganda", "nigeria": "Nigeria", "kenya": "Kenya",
    "germany": "Germany", "united kingdom": "UK", "uk": "UK",
    "united states": "US", "usa": "US", "india": "India",
    "south africa": "South Africa", "ghana": "Ghana", "tanzania": "Tanzania",
    "rwanda": "Rwanda", "ethiopia": "Ethiopia", "france": "France",
    "spain": "Spain", "brazil": "Brazil", "australia": "Australia",
    "canada": "Canada", "japan": "Japan", "china": "China", "uae": "UAE"
}


def det_country(t):
    t = t.lower()
    for w, c in COUNTRIES.items():
        if re.search(rf"\b{re.escape(w)}\b", t):
            return c
    return ""


def build_system(s):
    sid = s.get("sid", "default")
    shared_mem = get_mem(sid, "shared")
    proj_mem = get_mem(sid, f"proj:{s['project']}") if s.get("project") else []
    combined = (proj_mem + shared_mem)[:12]
    mem_txt = "\n".join(f"- {e['fact']} ({e['cat']})" for e in combined)

    return f"""Current date: {TODAY}
You are Bris AI, a crisp, high-precision assistant built for speed and clarity.

USER CONTEXT:
- Name: {s.get('name') or 'User'}
- Country: {s.get('country') or 'Unknown'}
- Language: {s.get('lang') or 'English'}
- Active Project: {s.get('project') or 'General'}
- Saved Memory:
{mem_txt if mem_txt else '(none yet)'}

CORE RULES:
1. Match the user's energy. Short greeting = one short sentence. Complex ask = structured, complete answer.
2. Never say "As an AI", "Great question", or apologize for file generation limits.
3. Never tell the user to copy-paste into Notepad or Word. When asked for spreadsheets, CRMs, or structured data, output clean Markdown tables directly—the interface automatically provides one-click Excel (.xlsx) download buttons for every table.
4. Double-check all Excel column letters and formulas so they match the exact headers you output.
5. Adapt currency, taxes, regulations, and local examples to the user's country ({s.get('country') or 'their context'}).
6. If an image is attached, analyze its contents directly and thoroughly.
7. Never print raw system labels or memory metadata in your response.
"""


def build_msgs(s, q, fc="", img_b64=""):
    ctx = ""
    if fc:
        ctx += f"Attached document text:\n{fc[:6000]}\n\n"

    skip_phrases = {
        "what do you see", "do it", "cool", "ok", "okay",
        "yes", "no", "i mean you", "continue", "go on"
    }
    clean_q = q.lower().strip().rstrip("?.!")
    if not img_b64 and len(clean_q.split()) > 3 and clean_q not in skip_phrases:
        sr = search(q)
        if sr:
            ctx += f"Web search context:\n{sr}\n\n"

    hist = s["messages"][-16:]
    msgs = [{"role": "system", "content": build_system(s)}]
    for m in hist[:-1]:
        msgs.append(m)

    if img_b64:
        prompt_text = (ctx + q) if ctx else (q or "Analyze this image in detail.")
        uc = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
        ]
    else:
        uc = (ctx + f"User request: {q}") if ctx else q

    msgs.append({"role": "user", "content": uc})
    return msgs


def stream_reply(sid, q, tier, fc="", img_b64=""):
    s = get_s(sid)
    stored_q = f"[Image attached] {q}".strip() if img_b64 else q
    s["messages"].append({"role": "user", "content": stored_q})

    c = det_country(q)
    if c:
        s["country"] = c

    msgs = build_msgs(s, q, fc, img_b64)
    mt = 8192 if tier == "pro" else 4096
    full = ""

    models = [VISION_MODEL] if img_b64 else ([PRIMARY] + [x for x in FALLBACK if x != PRIMARY])

    for model in models:
        try:
            stream = client.chat.completions.create(
                model=model,
                max_tokens=mt,
                temperature=0.5,
                messages=msgs,
                stream=True
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full += delta
                    yield f"data:{json.dumps({'t': delta})}\n\n"
            if full:
                break
        except Exception as e:
            print(f"Model {model} error: {e}", flush=True)
            full = ""
            continue

    if not full:
        full = "Could not process that request right now. Please try again."
        yield f"data:{json.dumps({'t': full})}\n\n"

    yield "data:[DONE]\n\n"
    s["messages"].append({"role": "assistant", "content": full})
    save_s(sid, s)
    extract_facts(sid, q, full)


app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.post("/ask")
async def ask(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    fc = ""
    img = ""
    if b.get("file_b64"):
        try:
            raw = base64.b64decode(b["file_b64"])
            fn = b.get("filename", "file")
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                img = b["file_b64"]
            else:
                fc = read_file(fn, raw)
        except Exception:
            fc = "[File decode error]"
    return StreamingResponse(
        stream_reply(sid, b.get("q", ""), b.get("tier", "free"), fc, img),
        media_type="text/event-stream"
    )


@app.post("/profile")
async def profile(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    s = get_s(sid)
    for k in ["name", "email", "country", "lang", "project"]:
        if k in b and b[k] is not None:
            s[k] = b[k].strip()
    save_s(sid, s)
    return {"ok": True, "profile": {k: s.get(k, "") for k in ["name", "email", "country", "lang", "project"]}}


@app.post("/clear")
async def clear_chat(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    s = get_s(sid)
    s["messages"] = []
    save_s(sid, s)
    return {"ok": True}


@app.post("/memory")
async def memory(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    s = get_s(sid)
    proj = s.get("project") or "general"
    return {
        "shared": get_mem(sid, "shared"),
        "project": get_mem(sid, f"proj:{proj}"),
        "project_name": proj,
        "count": len(s.get("messages", []))
    }


@app.post("/mem-edit")
async def mem_edit(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    pool = b.get("pool", "shared")
    entries = get_mem(sid, pool)
    action = b.get("action")
    if action == "delete":
        entries = [e for e in entries if e["fact"] != b.get("fact")]
    elif action == "add" and b.get("fact"):
        entries.append({"fact": b["fact"].strip(), "cat": "manual", "w": 5, "ts": TODAY})
    save_mem(sid, pool, entries)
    return {"ok": True, "entries": entries}


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Bris AI</title>
<link href="https://googleapis.com" rel="stylesheet">
<script src="https://jsdelivr.net"></script>
<script src="https://jsdelivr.net"></script>
<style>
:root{
  --bg:#090b10;
  --surface:#121621;
  --surface-2:#191f2e;
  --border:rgba(255,255,255,0.08);
  --text:#f1f5f9;
  --muted:#94a3b8;
  --accent:#6366f1;
  --accent-2:#8b5cf6;
}
*{margin:0;padding:0;box-sizing:border-box}
html,body{height:100dvh;overflow:hidden;font-family:'Plus Jakarta Sans',system-ui,sans-serif;background:var(--bg);color:var(--text)}
body{display:flex;flex-direction:column}

/* Header */
.hdr{height:56px;background:rgba(9,11,16,0.9);backdrop-filter:blur(12px);border-bottom:1px solid var(--border);padding:0 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0;z-index:20}
.hdr-left{display:flex;align-items:center;gap:10px}
.menu-btn{background:transparent;border:none;color:var(--text);font-size:20px;cursor:pointer;padding:6px;border-radius:8px}
.menu-btn:hover{background:var(--surface)}
.brand{display:flex;align-items:center;gap:9px}
.brand-icon{width:30px;height:30px;background:linear-gradient(135deg,var(--accent),var(--accent-2));border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px;color:#fff;box-shadow:0 2px 10px rgba(99,102,241,0.35)}
.brand-name{font-size:16px;font-weight:700;letter-spacing:-0.3px}
.hdr-right{display:flex;align-items:center;gap:8px}
.tier-pill{padding:4px 10px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--surface);color:var(--muted);cursor:pointer}
.tier-pill.pro{background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;border:none}
.user-pill{display:flex;align-items:center;gap:6px;padding:4px 10px 4px 5px;border-radius:99px;border:1px solid var(--border);background:var(--surface);cursor:pointer;font-size:12px;font-weight:500}
.user-av{width:22px;height:22px;border-radius:50%;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700}

/* Sidebar Drawer */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,0.65);backdrop-filter:blur(4px);display:none;z-index:40}
.overlay.show{display:block}
.drawer{position:fixed;top:0;left:-300px;width:290px;height:100dvh;background:var(--surface);border-right:1px solid var(--border);transition:left 0.25s ease;z-index:50;display:flex;flex-direction:column;padding:18px 14px}
.drawer.open{left:0}
.drawer-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px;padding:0 4px}
.new-chat-btn{width:100%;padding:11px 14px;border-radius:10px;background:linear-gradient(135deg,var(--accent),var(--accent-2));border:none;color:#fff;font-weight:600;font-size:13px;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;margin-bottom:16px}
.nav-label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.8px;margin:12px 8px 6px}
.nav-item{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13px;color:var(--text);transition:background 0.15s}
.nav-item:hover{background:var(--surface-2)}
.drawer-footer{margin-top:auto;padding-top:12px;border-top:1px solid var(--border);font-size:12px;color:var(--muted)}

/* Chat Area */
.chat-wrap{flex:1;overflow-y:auto;padding:20px 16px;scroll-behavior:smooth}
.chat-inner{max-width:740px;margin:0 auto;display:flex;flex-direction:column;gap:20px}

/* Empty Welcome State */
.welcome{margin:auto;text-align:center;max-width:520px;padding:30px 10px}
.welcome h1{font-size:24px;font-weight:700;margin-bottom:8px;letter-spacing:-0.5px}
.welcome p{font-size:14px;color:var(--muted);margin-bottom:24px;line-height:1.5}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left}
@media(max-width:520px){.chips{grid-template-columns:1fr}}
.chip{background:var(--surface);border:1px solid var(--border);padding:12px 14px;border-radius:12px;cursor:pointer;transition:border-color 0.15s,transform 0.15s}
.chip:hover{border-color:var(--accent);transform:translateY(-1px)}
.chip-title{font-size:13px;font-weight:600;margin-bottom:3px;color:var(--text)}
.chip-sub{font-size:11px;color:var(--muted)}

/* Messages */
.msg{display:flex;flex-direction:column;animation:fadeUp 0.2s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.msg.user{align-items:flex-end}
.msg.user .bubble{background:var(--surface-2);border:1px solid var(--border);color:var(--text);padding:11px 15px;border-radius:18px 18px 4px 18px;max-width:85%;font-size:14px;line-height:1.55;word-break:break-word}
.msg.user img.att-img{max-width:200px;max-height:200px;border-radius:12px;margin-bottom:8px;display:block;border:1px solid var(--border)}
.msg.user .att-badge{display:inline-block;background:rgba(99,102,241,0.15);color:#a5b4fc;font-size:11px;padding:4px 8px;border-radius:6px;margin-bottom:6px}

.msg.ai{align-items:flex-start}
.msg.ai .bubble{width:100%;font-size:14.5px;line-height:1.68;color:var(--text)}
.msg.ai h1,.msg.ai h2,.msg.ai h3{margin:16px 0 8px;font-weight:700;letter-spacing:-0.3px}
.msg.ai h1{font-size:19px}.msg.ai h2{font-size:16.5px}.msg.ai h3{font-size:15px}
.msg.ai p{margin-bottom:10px}
.msg.ai ul,.msg.ai ol{margin:8px 0 12px 20px}
.msg.ai li{margin-bottom:5px}
.msg.ai code{font-family:'JetBrains Mono',monospace;background:var(--surface-2);padding:2px 6px;border-radius:5px;font-size:12.5px;color:#c4b5fd}
.msg.ai pre{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px;overflow-x:auto;margin:10px 0;position:relative}
.msg.ai pre code{background:none;padding:0;color:#e2e8f0}

/* Tables & Action Bars */
.table-box{margin:12px 0;border:1px solid var(--border);border-radius:10px;overflow:hidden;background:var(--surface)}
.table-scroll{overflow-x:auto}
.msg.ai table{width:100%;border-collapse:collapse;font-size:13px}
.msg.ai th{background:var(--surface-2);text-align:left;padding:9px 12px;font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap}
.msg.ai td{padding:8px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
.msg.ai tr:last-child td{border-bottom:none}
.table-bar{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(255,255,255,0.02);border-top:1px solid var(--border)}
.dl-btn{background:var(--accent);color:#fff;border:none;padding:6px 12px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.dl-btn:hover{opacity:0.9}
.copy-btn{background:var(--surface-2);color:var(--text);border:1px solid var(--border);padding:4px 9px;border-radius:6px;font-size:11px;cursor:pointer}

/* Composer */
.composer-wrap{padding:10px 16px 14px;background:var(--bg);border-top:1px solid var(--border);flex-shrink:0}
.composer{max-width:740px;margin:0 auto;background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:8px 10px;display:flex;flex-direction:column;gap:6px}
.composer:focus-within{border-color:var(--accent)}
.preview-bar{display:none;align-items:center;gap:8px;padding:4px 6px;background:var(--surface-2);border-radius:8px;font-size:12px}
.preview-bar.show{display:flex}
.preview-bar img{width:34px;height:34px;object-fit:cover;border-radius:6px}
.input-row{display:flex;align-items:flex-end;gap:8px}
.attach-btn{width:36px;height:36px;border-radius:10px;border:1px solid var(--border);background:var(--surface-2);color:var(--text);font-size:18px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
textarea{flex:1;background:transparent;border:none;color:var(--text);font-family:inherit;font-size:14px;line-height:1.45;resize:none;max-height:130px;padding:7px 4px;outline:none}
.send-btn{width:36px;height:36px;border-radius:10px;border:none;background:#fff;color:#000;font-weight:700;font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.send-btn:disabled{opacity:0.4;cursor:not-allowed}

/* Modals */
.modal{position:fixed;inset:0;background:rgba(0,0,0,0.75);display:none;align-items:center;justify-content:center;z-index:70;padding:16px}
.modal.show{display:flex}
.modal-card{background:var(--surface);border:1px solid var(--border);border-radius:16px;width:100%;max-width:440px;padding:20px;max-height:85dvh;overflow-y:auto}
.modal-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.modal-hdr h3{font-size:16px;font-weight:700}
.close-x{background:none;border:none;color:var(--muted);font-size:20px;cursor:pointer}
.field{margin-bottom:12px}
.field label{display:block;font-size:12px;color:var(--muted);margin-bottom:5px}
.field input,.field select{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:13px;outline:none}
.primary-btn{width:100%;padding:11px;border-radius:10px;border:none;background:var(--accent);color:#fff;font-weight:600;font-size:14px;cursor:pointer;margin-top:6px}
.mem-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 11px;background:var(--bg);border:1px solid var(--border);border-radius:9px;margin-bottom:8px;font-size:12.5px}
.del-mem{background:none;border:none;color:#f87171;cursor:pointer;font-size:12px;font-weight:600}
</style>
</head>
<body>

<header class="hdr">
  <div class="hdr-left">
    <button class="menu-btn" onclick="toggleDrawer()">☰</button>
    <div class="brand">
      <div class="brand-icon">B</div>
      <span class="brand-name">Bris AI</span>
    </div>
  </div>
  <div class="hdr-right">
    <button id="tierBtn" class="tier-pill" onclick="toggleTier()">Free</button>
    <div class="user-pill" onclick="openProfile()">
      <div class="user-av" id="userAv">U</div>
      <span id="userName">Profile</span>
    </div>
  </div>
</header>

<div class="overlay" id="overlay" onclick="toggleDrawer()"></div>
<aside class="drawer" id="drawer">
  <div class="drawer-top">
    <span style="font-weight:700;font-size:15px">Workspace</span>
    <button class="close-x" onclick="toggleDrawer()">✕</button>
  </div>
  <button class="new-chat-btn" onclick="newChat()">+ New Chat</button>
  <div class="nav-label">Tools & Context</div>
  <div class="nav-item" onclick="openMemory()">🧠 Memory Store</div>
  <div class="nav-item" onclick="openProfile()">👤 Profile & Project</div>
  <div class="drawer-footer">
    <div id="projBadge">Project: General</div>
  </div>
</aside>

<main class="chat-wrap" id="chatWrap">
  <div class="chat-inner" id="chatInner">
    <div class="welcome" id="welcomeScreen">
      <h1>What are we building today?</h1>
      <p>Ask anything, upload screenshots or documents, or generate downloadable Excel spreadsheets and reports.</p>
      <div class="chips">
        <div class="chip" onclick="usePrompt('Build an Excel-ready CRM table for an EV fleet business in Uganda with formulas')">
          <div class="chip-title">📊 Excel CRM Template</div>
          <div class="chip-sub">Contacts, pipeline stages & formulas</div>
        </div>
        <div class="chip" onclick="usePrompt('Analyze the Electric Vehicle market opportunity for commercial fleets in Uganda')">
          <div class="chip-title">⚡ EV Market Analysis</div>
          <div class="chip-sub">TCO, infrastructure & fleet strategy</div>
        </div>
        <div class="chip" onclick="usePrompt('Create a monthly cashflow and expense tracker table with Excel formulas')">
          <div class="chip-title">💰 Financial Tracker</div>
          <div class="chip-sub">Exportable .xlsx budget sheet</div>
        </div>
        <div class="chip" onclick="usePrompt('Draft a crisp B2B partnership proposal email for fleet electrification')">
          <div class="chip-title">✉️ B2B Outreach Draft</div>
          <div class="chip-sub">High-converting executive pitch</div>
        </div>
      </div>
    </div>
  </div>
</main>

<div class="composer-wrap">
  <div class="composer">
    <div class="preview-bar" id="previewBar">
      <img id="previewImg" src="" alt="" style="display:none">
      <span id="previewName" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
      <button class="close-x" style="font-size:15px" onclick="clearFile()">✕</button>
    </div>
    <div class="input-row">
      <input type="file" id="fileInput" hidden accept="image/*,.pdf,.docx,.txt,.csv,.md">
      <button class="attach-btn" onclick="document.getElementById('fileInput').click()" title="Attach image or file">+</button>
      <textarea id="promptInput" rows="1" placeholder="Ask Bris AI anything..." onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMessage()">↑</button>
    </div>
  </div>
</div>

<!-- Profile Modal -->
<div class="modal" id="profileModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Profile & Workspace</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>
    <div class="field"><label>Full Name</label><input id="pName" placeholder="e.g. Sserugo Blair"></div>
    <div class="field"><label>Email</label><input id="pEmail" placeholder="name@company.com"></div>
    <div class="field"><label>Country</label><input id="pCountry" placeholder="e.g. Uganda"></div>
    <div class="field"><label>Active Project (isolates project memory)</label><input id="pProject" placeholder="e.g. EV Fleet CRM"></div>
    <button class="primary-btn" onclick="saveProfile()">Save Settings</button>
  </div>
</div>

<!-- Memory Modal -->
<div class="modal" id="memoryModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Saved Memory</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>
    <p style="font-size:12px;color:var(--muted);margin-bottom:12px">Facts Bris AI remembers across your conversations.</p>
    <div id="memList"></div>
  </div>
</div>

<script>
const sid = localStorage.getItem("bris_sid") || ("u_" + Math.random().toString(36).slice(2, 11));
localStorage.setItem("bris_sid", sid);

let tier = localStorage.getItem("bris_tier") || "free";
let attachedFile = null;
let isStreaming = false;

function initUI() {
  updateTierUI();
  const savedName = localStorage.getItem("bris_name");
  const savedProj = localStorage.getItem("bris_project");
  if (savedName) {
    document.getElementById("userName").textContent = savedName.split(" ")[0];
    document.getElementById("userAv").textContent = savedName[0].toUpperCase();
  }
  if (savedProj) {
    document.getElementById("projBadge").textContent = "Project: " + savedProj;
  }
}

function toggleDrawer() {
  document.getElementById("drawer").classList.toggle("open");
  document.getElementById("overlay").classList.toggle("show");
}

function closeModals() {
  document.querySelectorAll(".modal").forEach(m => m.classList.remove("show"));
}

function toggleTier() {
  tier = tier === "free" ? "pro" : "free";
  localStorage.setItem("bris_tier", tier);
  updateTierUI();
}

function updateTierUI() {
  const btn = document.getElementById("tierBtn");
  btn.textContent = tier === "pro" ? "Pro" : "Free";
  btn.classList.toggle("pro", tier === "pro");
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 130) + "px";
}

function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function usePrompt(txt) {
  const inp = document.getElementById("promptInput");
  inp.value = txt;
  autoResize(inp);
  sendMessage();
}

document.getElementById("fileInput").addEventListener("change", function(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function() {
    const base64 = reader.result.split(",")[1];
    const isImg = file.type.startsWith("image/");
    attachedFile = {
      name: file.name,
      b64: base64,
      isImg: isImg,
      previewUrl: isImg ? reader.result : null
    };
    document.getElementById("previewName").textContent = file.name;
    const pImg = document.getElementById("previewImg");
    if (isImg) {
      pImg.src = reader.result;
      pImg.style.display = "block";
    } else {
      pImg.style.display = "none";
    }
    document.getElementById("previewBar").classList.add("show");
  };
  reader.readAsDataURL(file);
});

function clearFile() {
  attachedFile = null;
  document.getElementById("fileInput").value = "";
  document.getElementById("previewBar").classList.remove("show");
}

function appendUserMsg(text, fileObj) {
  const welcome = document.getElementById("welcomeScreen");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = "msg user";
  let mediaHtml = "";
  if (fileObj) {
    if (fileObj.isImg && fileObj.previewUrl) {
      mediaHtml = `<img class="att-img" src="${fileObj.previewUrl}" alt="upload">`;
    } else {
      mediaHtml = `<div class="att-badge">📎 ${fileObj.name}</div>`;
    }
  }
  div.innerHTML = `<div class="bubble">${mediaHtml}<div>${escapeHtml(text)}</div></div>`;
  document.getElementById("chatInner").appendChild(div);
  scrollBottom();
}

function createAIMsg() {
  const div = document.createElement("div");
  div.className = "msg ai";
  div.innerHTML = `<div class="bubble"><span style="color:var(--muted)">Thinking...</span></div>`;
  document.getElementById("chatInner").appendChild(div);
  scrollBottom();
  return div.querySelector(".bubble");
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function enhanceRenderedContent(container) {
  // Wrap every table in a scrollable card with an Excel (.xlsx) download button
  container.querySelectorAll("table").forEach((table, idx) => {
    if (table.parentElement.classList.contains("table-scroll")) return;
    const box = document.createElement("div");
    box.className = "table-box";
    const scroll = document.createElement("div");
    scroll.className = "table-scroll";
    table.parentNode.insertBefore(box, table);
    scroll.appendChild(table);
    box.appendChild(scroll);

    const bar = document.createElement("div");
    bar.className = "table-bar";
    bar.innerHTML = `<span style="font-size:11px;color:var(--muted)">Spreadsheet Table</span>`;
    const btn = document.createElement("button");
    btn.className = "dl-btn";
    btn.textContent = "⬇ Download .xlsx";
    btn.onclick = () => exportTableToExcel(table, `bris_export_${idx + 1}.xlsx`);
    bar.appendChild(btn);
    box.appendChild(bar);
  });

  // Add Copy buttons to code blocks
  container.querySelectorAll("pre").forEach(pre => {
    if (pre.querySelector(".copy-btn")) return;
    const btn = document.createElement("button");
    btn.className = "copy-btn";
    btn.style.position = "absolute";
    btn.style.top = "8px";
    btn.style.right = "8px";
    btn.textContent = "Copy";
    btn.onclick = () => {
      navigator.clipboard.writeText(pre.innerText.replace("Copy", "").trim());
      btn.textContent = "Copied!";
      setTimeout(() => btn.textContent = "Copy", 1500);
    };
    pre.appendChild(btn);
  });
}

function exportTableToExcel(tableEl, filename) {
  const wb = XLSX.utils.table_to_book(tableEl, { sheet: "Sheet1" });
  XLSX.writeFile(wb, filename);
}

function scrollBottom() {
  const wrap = document.getElementById("chatWrap");
  wrap.scrollTop = wrap.scrollHeight;
}

async function sendMessage() {
  if (isStreaming) return;
  const inp = document.getElementById("promptInput");
  const q = inp.value.trim();
  if (!q && !attachedFile) return;

  const currentFile = attachedFile;
  appendUserMsg(q || "Analyze this file", currentFile);

  inp.value = "";
  inp.style.height = "auto";
  clearFile();

  isStreaming = true;
  document.getElementById("sendBtn").disabled = true;
  const aiBubble = createAIMsg();
  let rawText = "";

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sid,
        q: q || "Analyze this attachment",
        tier,
        file_b64: currentFile ? currentFile.b64 : "",
        filename: currentFile ? currentFile.name : ""
      })
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, { stream: true });
      const lines = chunk.split("\n");
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const parsed = JSON.parse(payload);
          if (parsed.t) {
            rawText += parsed.t;
            aiBubble.innerHTML = marked.parse(rawText);
            scrollBottom();
          }
        } catch (e) {}
      }
    }
    enhanceRenderedContent(aiBubble);
  } catch (err) {
    aiBubble.innerHTML = `<span style="color:#f87171">Network error. Please check your connection and try again.</span>`;
  } finally {
    isStreaming = false;
    document.getElementById("sendBtn").disabled = false;
    scrollBottom();
  }
}

async function newChat() {
  await fetch("/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid })
  });
  location.reload();
}

function openProfile() {
  if (document.getElementById("drawer").classList.contains("open")) toggleDrawer();
  document.getElementById("pName").value = localStorage.getItem("bris_name") || "";
  document.getElementById("pEmail").value = localStorage.getItem("bris_email") || "";
  document.getElementById("pCountry").value = localStorage.getItem("bris_country") || "";
  document.getElementById("pProject").value = localStorage.getItem("bris_project") || "";
  document.getElementById("profileModal").classList.add("show");
}

async function saveProfile() {
  const name = document.getElementById("pName").value.trim();
  const email = document.getElementById("pEmail").value.trim();
  const country = document.getElementById("pCountry").value.trim();
  const project = document.getElementById("pProject").value.trim();

  localStorage.setItem("bris_name", name);
  localStorage.setItem("bris_email", email);
  localStorage.setItem("bris_country", country);
  localStorage.setItem("bris_project", project);

  await fetch("/profile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid, name, email, country, project })
  });

  initUI();
  closeModals();
}

async function openMemory() {
  if (document.getElementById("drawer").classList.contains("open")) toggleDrawer();
  const res = await fetch("/memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid })
  });
  const data = await res.json();
  const list = document.getElementById("memList");
  list.innerHTML = "";

  const all = [
    ...data.shared.map(x => ({ ...x, pool: "shared" })),
    ...data.project.map(x => ({ ...x, pool: "proj:" + data.project_name }))
  ];

  if (!all.length) {
    list.innerHTML = `<div style="color:var(--muted);font-size:13px">No memories saved yet. Chat naturally and Bris AI will remember key details.</div>`;
  } else {
    all.forEach(item => {
      const row = document.createElement("div");
      row.className = "mem-item";
      row.innerHTML = `<span>${escapeHtml(item.fact)} <small style="color:var(--muted)">(${item.pool})</small></span>`;
      const del = document.createElement("button");
      del.className = "del-mem";
      del.textContent = "Delete";
      del.onclick = async () => {
        await fetch("/mem-edit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sid, pool: item.pool, action: "delete", fact: item.fact })
        });
        openMemory();
      };
      row.appendChild(del);
      list.appendChild(row);
    });
  }
  document.getElementById("memoryModal").classList.add("show");
}

initUI();
</script>
</body>
</html>
"""
