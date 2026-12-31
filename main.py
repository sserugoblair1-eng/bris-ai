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

PRIMARY = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FALLBACK = ["llama-3.1-8b-instant", "gemma2-9b-it"]
TODAY = datetime.date.today().strftime("%B %d, %Y")


def search(q, n=4):
    try:
        r = DDGS().text(q, max_results=n, timeout=6)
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
        "project": "",
        "tier": "free"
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
            model="llama-3.1-8b-instant",
            max_tokens=180,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f'Current date: {TODAY}. Extract 0-2 salient user facts from this exchange. '
                        'Return JSON array of {"fact":"...","cat":"...","w":1-5}. '
                        'Categories: role, preference, project, location, format, other. '
                        'Never extract IDs, passwords, politics, or religion. If none, return [].'
                    )
                },
                {"role": "user", "content": f"Q: {question[:400]}\nA: {reply[:400]}"}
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


def build_system(s):
    sid = s.get("sid", "default")
    shared_mem = get_mem(sid, "shared")
    proj_mem = get_mem(sid, f"proj:{s['project']}") if s.get("project") else []
    combined = (proj_mem + shared_mem)[:12]
    mem_txt = "\n".join(f"- {e['fact']} ({e['cat']})" for e in combined)
    lang = s.get("lang") or "English"
    tier = s.get("tier") or "free"

    return f"""Current date: {TODAY}
You are Bris AI, a crisp, high-precision assistant built for speed, clarity, and practical execution.

USER CONTEXT:
- Name: {s.get('name') or 'User'}
- Country: {s.get('country') or 'Unknown'}
- Preferred Language: {lang}
- Plan Tier: {tier.upper()}
- Active Project: {s.get('project') or 'General'}
- Saved Memory:
{mem_txt if mem_txt else '(none yet)'}

CORE RULES:
1. Always reply in {lang} unless the user explicitly asks for another language.
2. Match the user's energy. Short greeting = one short sentence. Complex ask = structured, complete answer.
3. Never say "As an AI", "Great question", or apologize for file generation limits.
4. Never tell the user to copy-paste into Notepad or Word. Output clean Markdown tables directly—the interface automatically attaches one-click Excel (.xlsx) download buttons to every table.
5. Double-check all Excel column letters and formulas so they match your exact headers.
6. Adapt currency, taxes, regulations, and local examples to {s.get('country') or 'the user context'}.
7. If an image or document is attached, analyze its contents directly and thoroughly.
"""


def build_msgs(s, q, fc="", img_b64=""):
    ctx = ""
    if fc:
        ctx += f"Attached document content:\n{fc[:7000]}\n\n"

    skip_phrases = {
        "what do you see", "do it", "cool", "ok", "okay",
        "yes", "no", "i mean you", "continue", "go on", "hi", "hello"
    }
    clean_q = q.lower().strip().rstrip("?.!")
    if not img_b64 and not fc and len(clean_q.split()) > 4 and clean_q not in skip_phrases:
        sr = search(q)
        if sr:
            ctx += f"Web search context:\n{sr}\n\n"

    hist = s["messages"][-14:]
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
    s["tier"] = tier
    stored_q = f"[Attachment] {q}".strip() if (img_b64 or fc) else q
    s["messages"].append({"role": "user", "content": stored_q})

    msgs = build_msgs(s, q, fc, img_b64)
    mt = 8192 if tier == "pro" else (5120 if tier == "standard" else 3072)
    full = ""

    models = [VISION_MODEL] if img_b64 else ([PRIMARY] + FALLBACK)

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
        full = "Could not reach the model right now. Please try again."
        yield f"data:{json.dumps({'t': full})}\n\n"

    yield "data:[DONE]\n\n"
    s["messages"].append({"role": "assistant", "content": full})
    save_s(sid, s)
    extract_facts(sid, q, full)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "date": TODAY}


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
    for k in ["name", "email", "country", "lang", "project", "tier"]:
        if k in b and b[k] is not None:
            s[k] = str(b[k]).strip()
    save_s(sid, s)
    return {"ok": True}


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
        "project_name": proj
    }


@app.post("/mem-edit")
async def mem_edit(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    pool = b.get("pool", "shared")
    entries = get_mem(sid, pool)
    if b.get("action") == "delete":
        entries = [e for e in entries if e["fact"] != b.get("fact")]
    save_mem(sid, pool, entries)
    return {"ok": True}


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Bris AI</title>
<link href="https://googleapis.com" rel="stylesheet">
<script src="https://jsdelivr.net"></script>
<style>
:root{
  --bg:#050508;
  --surface:#0e0f17;
  --surface-2:#161826;
  --border:rgba(139,92,246,0.16);
  --text:#f8fafc;
  --muted:#94a3b8;
  --accent:#7c3aed;
  --accent-2:#6366f1;
  --font-main:'Plus Jakarta Sans',system-ui,sans-serif;
}
*{margin:0;padding:0;box-sizing:border-box}
html,body{height:100dvh;overflow:hidden;font-family:var(--font-main);background:var(--bg);color:var(--text)}
body{display:flex;flex-direction:column;background-image:radial-gradient(circle at 50% 0%,rgba(124,58,237,0.12),transparent 55%)}

/* Header */
.hdr{height:58px;background:rgba(5,5,8,0.88);backdrop-filter:blur(14px);border-bottom:1px solid var(--border);padding:0 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0;z-index:20}
.hdr-left{display:flex;align-items:center;gap:10px}
.menu-btn{background:transparent;border:none;color:var(--text);font-size:20px;cursor:pointer;padding:6px;border-radius:8px}
.menu-btn:hover{background:var(--surface-2)}
.brand{display:flex;align-items:center;gap:9px}
.brand-icon{width:32px;height:32px;background:linear-gradient(135deg,var(--accent),var(--accent-2));border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:15px;color:#fff;box-shadow:0 0 18px rgba(124,58,237,0.45)}
.brand-name{font-size:16px;font-weight:700;letter-spacing:-0.3px}
.hdr-right{display:flex;align-items:center;gap:8px}
.tier-badge{padding:4px 10px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--surface);color:#c4b5fd;cursor:pointer;text-transform:capitalize}
.tier-badge.pro{background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;border:none}
.user-pill{display:flex;align-items:center;gap:7px;padding:4px 11px 4px 5px;border-radius:99px;border:1px solid var(--border);background:var(--surface);cursor:pointer;font-size:12px;font-weight:500}
.user-av{width:24px;height:24px;border-radius:50%;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;overflow:hidden}
.user-av img{width:100%;height:100%;object-fit:cover}

/* Sidebar Drawer */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,0.72);backdrop-filter:blur(4px);display:none;z-index:40}
.overlay.show{display:block}
.drawer{position:fixed;top:0;left:-300px;width:290px;height:100dvh;background:var(--surface);border-right:1px solid var(--border);transition:left 0.25s ease;z-index:50;display:flex;flex-direction:column;padding:18px 14px}
.drawer.open{left:0}
.drawer-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;padding:0 4px}
.new-chat-btn{width:100%;padding:11px 14px;border-radius:11px;background:linear-gradient(135deg,var(--accent),var(--accent-2));border:none;color:#fff;font-weight:600;font-size:13px;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;margin-bottom:16px;box-shadow:0 4px 14px rgba(124,58,237,0.3)}
.nav-label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.8px;margin:12px 8px 6px}
.nav-item{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13.5px;color:var(--text);transition:background 0.15s}
.nav-item:hover{background:var(--surface-2)}
.drawer-footer{margin-top:auto;padding-top:12px;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:4px}

/* Chat Area */
.chat-wrap{flex:1;overflow-y:auto;padding:20px 16px;scroll-behavior:smooth}
.chat-inner{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:20px}

/* Welcome Screen */
.welcome{margin:auto;text-align:center;max-width:540px;padding:24px 10px}
.welcome h1{font-size:25px;font-weight:700;margin-bottom:8px;letter-spacing:-0.5px;background:linear-gradient(to right,#fff,#c4b5fd);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.welcome p{font-size:14px;color:var(--muted);margin-bottom:24px;line-height:1.55}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left}
@media(max-width:520px){.chips{grid-template-columns:1fr}}
.chip{background:var(--surface);border:1px solid var(--border);padding:13px 15px;border-radius:13px;cursor:pointer;transition:all 0.15s}
.chip:hover{border-color:var(--accent);background:var(--surface-2);transform:translateY(-1px)}
.chip-title{font-size:13px;font-weight:600;margin-bottom:3px;color:var(--text)}
.chip-sub{font-size:11.5px;color:var(--muted)}

/* Messages */
.msg{display:flex;flex-direction:column;animation:fadeUp 0.2s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.msg.user{align-items:flex-end}
.msg.user .bubble{background:linear-gradient(135deg,rgba(124,58,237,0.22),rgba(99,102,241,0.18));border:1px solid rgba(139,92,246,0.35);color:var(--text);padding:11px 15px;border-radius:18px 18px 4px 18px;max-width:85%;font-size:14px;line-height:1.55;word-break:break-word}
.msg.user img.att-img{max-width:200px;max-height:200px;border-radius:12px;margin-bottom:8px;display:block;border:1px solid var(--border)}
.msg.user .att-badge{display:inline-block;background:rgba(124,58,237,0.25);color:#ddd6fe;font-size:11.5px;padding:4px 9px;border-radius:7px;margin-bottom:6px}

.msg.ai{align-items:flex-start}
.msg.ai .bubble{width:100%;font-size:14.5px;line-height:1.68;color:var(--text)}
.msg.ai h1,.msg.ai h2,.msg.ai h3{margin:16px 0 8px;font-weight:700;color:#fff}
.msg.ai h1{font-size:19px}.msg.ai h2{font-size:16.5px}.msg.ai h3{font-size:15px}
.msg.ai p{margin-bottom:10px}
.msg.ai ul,.msg.ai ol{margin:8px 0 12px 20px}
.msg.ai li{margin-bottom:5px}
.msg.ai code{font-family:'JetBrains Mono',monospace;background:var(--surface-2);padding:2px 6px;border-radius:5px;font-size:12.5px;color:#c4b5fd}
.msg.ai pre{background:var(--surface);border:1px solid var(--border);border-radius:11px;padding:12px;overflow-x:auto;margin:10px 0;position:relative}
.msg.ai pre code{background:none;padding:0;color:#e2e8f0}

/* Msg Actions (Speak / Copy) */
.msg-actions{display:flex;gap:8px;margin-top:8px}
.act-btn{background:var(--surface);border:1px solid var(--border);color:var(--muted);padding:4px 10px;border-radius:7px;font-size:11.5px;cursor:pointer;display:inline-flex;align-items:center;gap:5px}
.act-btn:hover{color:#fff;border-color:var(--accent)}

/* Tables */
.table-box{margin:12px 0;border:1px solid var(--border);border-radius:11px;overflow:hidden;background:var(--surface)}
.table-scroll{overflow-x:auto}
.msg.ai table{width:100%;border-collapse:collapse;font-size:13px}
.msg.ai th{background:var(--surface-2);text-align:left;padding:9px 12px;font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap;color:#ddd6fe}
.msg.ai td{padding:8px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
.msg.ai tr:last-child td{border-bottom:none}
.table-bar{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(124,58,237,0.06);border-top:1px solid var(--border)}
.dl-btn{background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;border:none;padding:6px 12px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer}

/* Composer */
.composer-wrap{padding:10px 16px 14px;background:var(--bg);border-top:1px solid var(--border);flex-shrink:0}
.composer{max-width:760px;margin:0 auto;background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:8px 10px;display:flex;flex-direction:column;gap:6px}
.composer:focus-within{border-color:var(--accent);box-shadow:0 0 0 2px rgba(124,58,237,0.18)}
.preview-bar{display:none;align-items:center;gap:8px;padding:5px 8px;background:var(--surface-2);border-radius:9px;font-size:12px}
.preview-bar.show{display:flex}
.preview-bar img{width:34px;height:34px;object-fit:cover;border-radius:6px}
.input-row{display:flex;align-items:flex-end;gap:7px}
.icon-btn{width:36px;height:36px;border-radius:10px;border:1px solid var(--border);background:var(--surface-2);color:var(--text);font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.icon-btn.recording{background:#dc2626;border-color:#ef4444;color:#fff;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.6}}
textarea{flex:1;background:transparent;border:none;color:var(--text);font-family:inherit;font-size:14px;line-height:1.45;resize:none;max-height:130px;padding:7px 4px;outline:none}
.send-btn{width:36px;height:36px;border-radius:10px;border:none;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;font-weight:700;font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.send-btn:disabled{opacity:0.4;cursor:not-allowed}

/* Modals */
.modal{position:fixed;inset:0;background:rgba(0,0,0,0.78);backdrop-filter:blur(5px);display:none;align-items:center;justify-content:center;z-index:70;padding:16px}
.modal.show{display:flex}
.modal-card{background:var(--surface);border:1px solid var(--border);border-radius:18px;width:100%;max-width:460px;padding:20px;max-height:86dvh;overflow-y:auto}
.modal-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.modal-hdr h3{font-size:16px;font-weight:700}
.close-x{background:none;border:none;color:var(--muted);font-size:20px;cursor:pointer}
.field{margin-bottom:12px}
.field label{display:block;font-size:12px;color:var(--muted);margin-bottom:5px}
.field input,.field select{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:13px;outline:none}
.primary-btn{width:100%;padding:11px;border-radius:10px;border:none;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;font-weight:600;font-size:14px;cursor:pointer;margin-top:6px}

/* Subscription Cards */
.plans{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}
.plan-card{background:var(--bg);border:1px solid var(--border);border-radius:12px;padding:10px 8px;text-align:center;cursor:pointer;transition:all 0.15s}
.plan-card.active{border-color:var(--accent);background:rgba(124,58,237,0.15)}
.plan-name{font-size:12.5px;font-weight:700;margin-bottom:3px}
.plan-price{font-size:11px;color:#c4b5fd;margin-bottom:4px}
.plan-desc{font-size:10px;color:var(--muted);line-height:1.3}

.mem-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 11px;background:var(--bg);border:1px solid var(--border);border-radius:9px;margin-bottom:8px;font-size:12.5px}
.del-mem{background:none;border:none;color:#f87171;cursor:pointer;font-size:12px;font-weight:600}
.pulse-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--accent);margin-right:6px;animation:pulse 1s infinite}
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
    <button id="tierBtn" class="tier-badge" onclick="openSettings()">Free</button>
    <div class="user-pill" onclick="openProfile()">
      <div class="user-av" id="userAv">U</div>
      <span id="userName">Profile</span>
    </div>
  </div>
</header>

<div class="overlay" id="overlay" onclick="toggleDrawer()"></div>
<aside class="drawer" id="drawer">
  <div class="drawer-top">
    <span style="font-weight:700;font-size:15px">Bris Workspace</span>
    <button class="close-x" onclick="toggleDrawer()">✕</button>
  </div>
  <button class="new-chat-btn" onclick="newChat()">+ New Chat</button>
  <div class="nav-label">Menu</div>
  <div class="nav-item" onclick="openMemory()">🧠 Memory Store</div>
  <div class="nav-item" onclick="openProfile()">👤 Profile & Avatar</div>
  <div class="nav-item" onclick="openSettings()">⚙️ Settings & Plans</div>
  <div class="drawer-footer">
    <div id="projBadge">Project: General</div>
    <div id="langBadge">Language: English</div>
  </div>
</aside>

<main class="chat-wrap" id="chatWrap">
  <div class="chat-inner" id="chatInner">
    <div class="welcome" id="welcomeScreen">
      <h1>What are we building today?</h1>
      <p>Upload documents or images, speak your prompt, or generate downloadable Excel spreadsheets and analysis.</p>
      <div class="chips">
        <div class="chip" onclick="usePrompt('Build an Excel-ready CRM table for an EV fleet business with formulas')">
          <div class="chip-title">📊 Excel CRM Template</div>
          <div class="chip-sub">Contacts, pipeline & formulas</div>
        </div>
        <div class="chip" onclick="usePrompt('Analyze the Electric Vehicle market opportunity for commercial fleets')">
          <div class="chip-title">⚡ EV Market Analysis</div>
          <div class="chip-sub">TCO, charging & fleet strategy</div>
        </div>
        <div class="chip" onclick="usePrompt('Create a monthly cashflow and expense tracker table with formulas')">
          <div class="chip-title">💰 Financial Tracker</div>
          <div class="chip-sub">Exportable .xlsx budget sheet</div>
        </div>
        <div class="chip" onclick="usePrompt('Draft a crisp B2B partnership proposal email')">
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
      <button class="icon-btn" onclick="document.getElementById('fileInput').click()" title="Attach file or image">+</button>
      <button class="icon-btn" id="micBtn" onclick="toggleVoiceInput()" title="Speak prompt">🎤</button>
      <textarea id="promptInput" rows="1" placeholder="Ask or speak to Bris AI..." onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMessage()">↑</button>
    </div>
  </div>
</div>

<!-- Profile & Optional Avatar Modal -->
<div class="modal" id="profileModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Profile & Workspace</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>
    <div class="field">
      <label>Profile Photo (Optional)</label>
      <input type="file" id="avatarInput" accept="image/*" onchange="handleAvatarUpload(event)">
    </div>
    <div class="field"><label>Full Name</label><input id="pName" placeholder="e.g. Sserugo Blair"></div>
    <div class="field"><label>Email</label><input id="pEmail" placeholder="name@company.com"></div>
    <div class="field"><label>Country</label><select id="pCountry"></select></div>
    <div class="field"><label>Active Project (isolates project memory)</label><input id="pProject" placeholder="e.g. EV Fleet CRM"></div>
    <button class="primary-btn" onclick="saveProfile()">Save Profile</button>
  </div>
</div>

<!-- Settings, Typography, Language & Subscriptions Modal -->
<div class="modal" id="settingsModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Settings & Subscriptions</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>

    <label style="display:block;font-size:12px;color:var(--muted);margin-bottom:6px">Subscription Plan</label>
    <div class="plans">
      <div class="plan-card" id="plan-free" onclick="selectPlan('free')">
        <div class="plan-name">Free</div>
        <div class="plan-price">$0/mo</div>
        <div class="plan-desc">Core chat, vision & Excel export</div>
      </div>
      <div class="plan-card" id="plan-standard" onclick="selectPlan('standard')">
        <div class="plan-name">Standard</div>
        <div class="plan-price">$12/mo</div>
        <div class="plan-desc">Extended responses & project memory</div>
      </div>
      <div class="plan-card" id="plan-pro" onclick="selectPlan('pro')">
        <div class="plan-name">Pro</div>
        <div class="plan-price">$29/mo</div>
        <div class="plan-desc">Max context, deep analysis & priority</div>
      </div>
    </div>

    <div class="field">
      <label>Typography / Font Style</label>
      <select id="sFont" onchange="applyFont(this.value)">
        <option value="'Plus Jakarta Sans', sans-serif">Modern Geometric (Plus Jakarta Sans)</option>
        <option value="'Inter', sans-serif">Clean UI Sans (Inter)</option>
        <option value="'Georgia', serif">Editorial Serif (Georgia)</option>
        <option value="'JetBrains Mono', monospace">Technical Mono (JetBrains Mono)</option>
      </select>
    </div>

    <div class="field">
      <label>AI Response & Voice Language</label>
      <select id="sLang">
        <option value="English">English</option>
        <option value="Swahili">Kiswahili (Swahili)</option>
        <option value="Luganda">Luganda</option>
        <option value="French">Français (French)</option>
        <option value="Arabic">العربية (Arabic)</option>
        <option value="Spanish">Español (Spanish)</option>
        <option value="German">Deutsch (German)</option>
        <option value="Portuguese">Português (Portuguese)</option>
        <option value="Chinese">中文 (Chinese)</option>
        <option value="Hindi">हिन्दी (Hindi)</option>
      </select>
    </div>

    <button class="primary-btn" onclick="saveSettings()">Apply Settings</button>
  </div>
</div>

<!-- Memory Modal -->
<div class="modal" id="memoryModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Memory Store</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>
    <p style="font-size:12px;color:var(--muted);margin-bottom:12px">Facts Bris AI remembers across your sessions.</p>
    <div id="memList"></div>
  </div>
</div>

<script>
const COUNTRIES_LIST = [
  "Afghanistan","Albania","Algeria","Andorra","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan",
  "Bahamas","Bahrain","Bangladesh","Barbados","Belarus","Belgium","Belize","Benin","Bhutan","Bolivia",
  "Bosnia and Herzegovina","Botswana","Brazil","Brunei","Bulgaria","Burkina Faso","Burundi","Cambodia","Cameroon","Canada",
  "Cape Verde","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Croatia",
  "Cuba","Cyprus","Czech Republic","Denmark","Djibouti","Dominican Republic","DR Congo","Ecuador","Egypt","El Salvador",
  "Equatorial Guinea","Eritrea","Estonia","Eswatini","Ethiopia","Fiji","Finland","France","Gabon","Gambia",
  "Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guyana","Haiti","Honduras","Hungary",
  "Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy","Ivory Coast","Jamaica",
  "Japan","Jordan","Kazakhstan","Kenya","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho",
  "Liberia","Libya","Lithuania","Luxembourg","Madagascar","Malawi","Malaysia","Maldives","Mali","Malta",
  "Mauritania","Mauritius","Mexico","Moldova","Monaco","Mongolia","Montenegro","Morocco","Mozambique","Myanmar",
  "Namibia","Nepal","Netherlands","New Zealand","Nicaragua","Niger","Nigeria","North Macedonia","Norway","Oman",
  "Pakistan","Palestine","Panama","Papua New Guinea","Paraguay","Peru","Philippines","Poland","Portugal","Qatar",
  "Romania","Russia","Rwanda","Saudi Arabia","Senegal","Serbia","Seychelles","Sierra Leone","Singapore","Slovakia",
  "Slovenia","Somalia","South Africa","South Korea","South Sudan","Spain","Sri Lanka","Sudan","Suriname","Sweden",
  "Switzerland","Syria","Taiwan","Tajikistan","Tanzania","Thailand","Togo","Trinidad and Tobago","Tunisia","Turkey",
  "Turkmenistan","Uganda","Ukraine","United Arab Emirates","United Kingdom","United States","Uruguay","Uzbekistan",
  "Venezuela","Vietnam","Yemen","Zambia","Zimbabwe"
];

const sid = localStorage.getItem("bris_sid") || ("u_" + Math.random().toString(36).slice(2, 11));
localStorage.setItem("bris_sid", sid);

let tier = localStorage.getItem("bris_tier") || "free";
let attachedFile = null;
let isStreaming = false;
let recognition = null;

function populateCountries() {
  const sel = document.getElementById("pCountry");
  sel.innerHTML = `<option value="">Select Country...</option>` +
    COUNTRIES_LIST.map(c => `<option value="${c}">${c}</option>`).join("");
}

function applyFont(fontVal) {
  document.documentElement.style.setProperty("--font-main", fontVal);
  localStorage.setItem("bris_font", fontVal);
}

function initUI() {
  populateCountries();
  const savedFont = localStorage.getItem("bris_font");
  if (savedFont) {
    applyFont(savedFont);
    document.getElementById("sFont").value = savedFont;
  }

  const savedName = localStorage.getItem("bris_name");
  const savedAvatar = localStorage.getItem("bris_avatar");
  const savedProj = localStorage.getItem("bris_project");
  const savedLang = localStorage.getItem("bris_lang") || "English";

  if (savedName) {
    document.getElementById("userName").textContent = savedName.split(" ")[0];
    document.getElementById("userAv").textContent = savedName[0].toUpperCase();
  }
  if (savedAvatar) {
    document.getElementById("userAv").innerHTML = `<img src="${savedAvatar}" alt="av">`;
  }
  if (savedProj) {
    document.getElementById("projBadge").textContent = "Project: " + savedProj;
  }
  document.getElementById("langBadge").textContent = "Language: " + savedLang;
  updateTierUI();
}

function updateTierUI() {
  const btn = document.getElementById("tierBtn");
  btn.textContent = tier.charAt(0).toUpperCase() + tier.slice(1);
  btn.classList.toggle("pro", tier === "pro" || tier === "standard");
  document.querySelectorAll(".plan-card").forEach(el => el.classList.remove("active"));
  const activeCard = document.getElementById("plan-" + tier);
  if (activeCard) activeCard.classList.add("active");
}

function selectPlan(p) {
  tier = p;
  localStorage.setItem("bris_tier", p);
  updateTierUI();
}

function toggleDrawer() {
  document.getElementById("drawer").classList.toggle("open");
  document.getElementById("overlay").classList.toggle("show");
}

function closeModals() {
  document.querySelectorAll(".modal").forEach(m => m.classList.remove("show"));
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

/* Voice Listening (Speech-to-Text) */
function toggleVoiceInput() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    alert("Voice input is not supported in this browser. Try Chrome or Edge.");
    return;
  }
  const micBtn = document.getElementById("micBtn");
  if (recognition) {
    recognition.stop();
    recognition = null;
    micBtn.classList.remove("recording");
    return;
  }
  recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.interimResults = true;
  micBtn.classList.add("recording");

  recognition.onresult = (event) => {
    const transcript = Array.from(event.results).map(r => r[0].transcript).join("");
    const inp = document.getElementById("promptInput");
    inp.value = transcript;
    autoResize(inp);
  };
  recognition.onend = () => {
    micBtn.classList.remove("recording");
    recognition = null;
  };
  recognition.onerror = () => {
    micBtn.classList.remove("recording");
    recognition = null;
  };
  recognition.start();
}

/* Voice Speaking (Text-to-Speech) */
function speakText(text, btn) {
  if (!("speechSynthesis" in window)) return;
  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
    btn.textContent = "🔊 Listen";
    return;
  }
  const clean = text.replace(/[#*`|>_-]/g, " ");
  const utter = new SpeechSynthesisUtterance(clean);
  btn.textContent = "⏹ Stop";
  utter.onend = () => { btn.textContent = "🔊 Listen"; };
  window.speechSynthesis.speak(utter);
}

/* Built-in Zero-Dependency Markdown Renderer (Never Fails on CDN) */
function renderMarkdown(md) {
  let html = escapeHtml(md);

  // Code blocks
  html = html.replace(/```(\w*)\n([\s\(\S\)]*?)```/g, (_, lang, code) => {
    return `<pre><code>${code.trim()}</code></pre>`;
  });

  // Inline code
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

  // Tables
  html = html.replace(/((?:\|.*\|\n?)+)/g, (block) => {
    const lines = block.trim().split("\n").map(l => l.trim()).filter(Boolean);
    if (lines.length < 2 || !lines[1].includes("---")) return block;
    const parseRow = (row) => row.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
    const headers = parseRow(lines[0]);
    const rows = lines.slice(2).map(parseRow);
    let t = "<table><thead><tr>" + headers.map(h => `<th>${h}</th>`).join("") + "</tr></thead><tbody>";
    rows.forEach(r => {
      t += "<tr>" + r.map(c => `<td>${c}</td>`).join("") + "</tr>";
    });
    t += "</tbody></table>";
    return t;
  });

  // Headers
  html = html.replace(/^### (.*)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.*)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.*)$/gm, '<h1>$1</h1>');

  // Bold & Italic
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');

  // Lists
  html = html.replace(/^\s*[-*]\s+(.*)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');

  // Paragraphs / Line breaks
  html = html.replace(/\n{2,}/g, '</p><p>');
  html = html.replace(/\n/g, '<br>');
  return `<p>${html}</p>`;
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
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
      mediaHtml = `<div class="att-badge">📎 ${escapeHtml(fileObj.name)}</div>`;
    }
  }
  div.innerHTML = `<div class="bubble">${mediaHtml}<div>${escapeHtml(text)}</div></div>`;
  document.getElementById("chatInner").appendChild(div);
  scrollBottom();
}

function createAIMsg() {
  const div = document.createElement("div");
  div.className = "msg ai";
  div.innerHTML = `<div class="bubble"><span class="pulse-dot"></span><span style="color:var(--muted)">Generating response...</span></div>`;
  document.getElementById("chatInner").appendChild(div);
  scrollBottom();
  return div;
}

function enhanceRenderedContent(msgDiv, rawText) {
  const bubble = msgDiv.querySelector(".bubble");

  // Attach Excel download button to every table
  bubble.querySelectorAll("table").forEach((table, idx) => {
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
    bar.innerHTML = `<span style="font-size:11px;color:var(--muted)">Ready for Excel</span>`;
    const btn = document.createElement("button");
    btn.className = "dl-btn";
    btn.textContent = "⬇ Export .xlsx";
    btn.onclick = () => {
      if (typeof XLSX !== "undefined") {
        const wb = XLSX.utils.table_to_book(table, { sheet: "Sheet1" });
        XLSX.writeFile(wb, `bris_sheet_${idx + 1}.xlsx`);
      } else {
        exportTableCSV(table, `bris_sheet_${idx + 1}.csv`);
      }
    };
    bar.appendChild(btn);
    box.appendChild(bar);
  });

  // Add Speak & Copy actions below response
  const actions = document.createElement("div");
  actions.className = "msg-actions";

  const speakBtn = document.createElement("button");
  speakBtn.className = "act-btn";
  speakBtn.textContent = "🔊 Listen";
  speakBtn.onclick = () => speakText(rawText, speakBtn);

  const copyBtn = document.createElement("button");
  copyBtn.className = "act-btn";
  copyBtn.textContent = "📋 Copy";
  copyBtn.onclick = () => {
    navigator.clipboard.writeText(rawText);
    copyBtn.textContent = "✓ Copied";
    setTimeout(() => copyBtn.textContent = "📋 Copy", 1500);
  };

  actions.appendChild(speakBtn);
  actions.appendChild(copyBtn);
  msgDiv.appendChild(actions);
}

function exportTableCSV(tableEl, filename) {
  const rows = Array.from(tableEl.querySelectorAll("tr")).map(tr =>
    Array.from(tr.querySelectorAll("th,td")).map(td => `"${td.innerText.replace(/"/g, '""')}"`).join(",")
  ).join("\n");
  const blob = new Blob([rows], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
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
  const aiDiv = createAIMsg();
  const aiBubble = aiDiv.querySelector(".bubble");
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
            aiBubble.innerHTML = renderMarkdown(rawText);
            scrollBottom();
          }
        } catch (e) {}
      }
    }
    enhanceRenderedContent(aiDiv, rawText);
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

function handleAvatarUpload(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    localStorage.setItem("bris_avatar", reader.result);
    document.getElementById("userAv").innerHTML = `<img src="${reader.result}" alt="av">`;
  };
  reader.readAsDataURL(file);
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
    body: JSON.stringify({ sid, name, email, country, project, tier })
  });

  initUI();
  closeModals();
}

function openSettings() {
  if (document.getElementById("drawer").classList.contains("open")) toggleDrawer();
  document.getElementById("sLang").value = localStorage.getItem("bris_lang") || "English";
  updateTierUI();
  document.getElementById("settingsModal").classList.add("show");
}

async function saveSettings() {
  const lang = document.getElementById("sLang").value;
  localStorage.setItem("bris_lang", lang);

  await fetch("/profile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sid, lang, tier })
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
