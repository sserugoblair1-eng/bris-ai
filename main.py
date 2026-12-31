import os, json, base64, datetime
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

PRIMARY = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
FALLBACK = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
TODAY = datetime.date.today().strftime("%B %d, %Y")

try:
    LIVE_MODELS = {m.id for m in client.models.list().data}
    print("Active Groq models:", LIVE_MODELS, flush=True)
except Exception as e:
    LIVE_MODELS = set()
    print("Groq startup check:", e, flush=True)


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
        model = "openai/gpt-oss-20b" if (not LIVE_MODELS or "openai/gpt-oss-20b" in LIVE_MODELS) else PRIMARY
        r = client.chat.completions.create(
            model=model,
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
                    safe.append({"fact": f["fact"], "cat": cat, "w": f.get("w", 3), "ts": TODAY})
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


def build_system(s, req_lang="", voice_mode=False):
    sid = s.get("sid", "default")
    shared_mem = get_mem(sid, "shared")
    proj_mem = get_mem(sid, f"proj:{s['project']}") if s.get("project") else []
    combined = (proj_mem + shared_mem)[:12]
    mem_txt = "\n".join(f"- {e['fact']} ({e['cat']})" for e in combined)
    lang = req_lang or s.get("lang") or "English"
    tier = s.get("tier") or "free"

    voice_rule = (
        "VOICE MODE ACTIVE: Keep your reply conversational, natural, and concise (2-4 sentences max) "
        "without Markdown tables, asterisks, or bullet symbols so it reads smoothly aloud."
        if voice_mode else
        "Output clean Markdown tables directly when creating spreadsheets or structured data; the UI automatically attaches Excel (.csv) download buttons."
    )

    return f"""Current date: {TODAY}
You are Bris AI, a crisp, high-precision assistant.

USER CONTEXT:
- Name: {s.get('name') or 'User'}
- Country: {s.get('country') or 'Unknown'}
- Target Language: {lang}
- Plan Tier: {tier.upper()}
- Active Project: {s.get('project') or 'General'}
- Saved Memory:
{mem_txt if mem_txt else '(none yet)'}

CRITICAL LANGUAGE & BEHAVIOR RULES:
1. MANDATORY LANGUAGE: You MUST write your ENTIRE response in {lang}. Even if the user writes "Hi" or asks in English, respond strictly in {lang} unless they explicitly ask you to translate into another language.
2. Match the user's energy. Short greeting = one crisp sentence in {lang}. Complex ask = structured, complete answer in {lang}.
3. Never say "As an AI", "Great question", or apologize for file limits.
4. {voice_rule}
5. Adapt currency, taxes, regulations, and local examples to {s.get('country') or 'the user context'}.
6. If an image or document is attached, analyze its contents directly and thoroughly.
"""


def build_msgs(s, q, fc="", img_b64="", req_lang="", voice_mode=False):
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
    msgs = [{"role": "system", "content": build_system(s, req_lang, voice_mode)}]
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


def stream_reply(sid, q, tier, fc="", img_b64="", req_lang="", voice_mode=False):
    s = get_s(sid)
    s["tier"] = tier
    if req_lang:
        s["lang"] = req_lang
    stored_q = f"[Attachment] {q}".strip() if (img_b64 or fc) else q
    s["messages"].append({"role": "user", "content": stored_q})

    msgs = build_msgs(s, q, fc, img_b64, req_lang, voice_mode)
    mt = 8192 if tier == "pro" else (5120 if tier == "standard" else 3072)
    full = ""

    candidates = [VISION_MODEL] if img_b64 else ([PRIMARY] + FALLBACK)
    if LIVE_MODELS:
        filtered = [m for m in candidates if m in LIVE_MODELS]
        if not filtered:
            filtered = list(LIVE_MODELS)[:3]
        candidates = filtered

    last_err = "No models available."
    for model in candidates:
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
            last_err = str(e)
            print(f"Model {model} error: {last_err}", flush=True)
            full = ""
            continue

    if not full:
        full = f"Connection error ({last_err}). Check your Groq API key or try again."
        yield f"data:{json.dumps({'t': full})}\n\n"

    yield "data:[DONE]\n\n"
    s["messages"].append({"role": "assistant", "content": full})
    save_s(sid, s)
    extract_facts(sid, q, full)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "models": list(LIVE_MODELS)}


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
        stream_reply(
            sid,
            b.get("q", ""),
            b.get("tier", "free"),
            fc,
            img,
            b.get("lang", ""),
            bool(b.get("voice_mode", False))
        ),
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
<style>
:root{--bg:#000;--surface:#0c0c0c;--surface-2:#171717;--border:#262626;--text:#fff;--muted:#8e8e93;--font-main:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif}
*{margin:0;padding:0;box-sizing:border-box}
html,body{height:100dvh;overflow:hidden;font-family:var(--font-main);background:var(--bg);color:var(--text)}
body{display:flex;flex-direction:column}
.hdr{height:56px;background:rgba(0,0,0,0.92);border-bottom:1px solid var(--border);padding:0 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0;z-index:20}
.hdr-left{display:flex;align-items:center;gap:10px}
.menu-btn{background:transparent;border:none;color:var(--text);font-size:20px;cursor:pointer;padding:6px;border-radius:8px}
.brand{display:flex;align-items:center;gap:9px}
.brand-icon{width:30px;height:30px;background:#fff;color:#000;border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:15px}
.brand-name{font-size:16px;font-weight:700;letter-spacing:-0.3px}
.hdr-right{display:flex;align-items:center;gap:8px}
.tier-badge{padding:4px 11px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--surface);color:var(--text);cursor:pointer;text-transform:capitalize}
.tier-badge.pro{background:#fff;color:#000;border-color:#fff}
.user-pill{display:flex;align-items:center;gap:7px;padding:4px 11px 4px 5px;border-radius:99px;border:1px solid var(--border);background:var(--surface);cursor:pointer;font-size:12px;font-weight:500}
.user-av{width:23px;height:23px;border-radius:50%;background:#fff;color:#000;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;overflow:hidden}
.user-av img{width:100%;height:100%;object-fit:cover}
.overlay{position:fixed;inset:0;background:rgba(0,0,0,0.78);display:none;z-index:40}
.overlay.show{display:block}
.drawer{position:fixed;top:0;left:-300px;width:285px;height:100dvh;background:var(--surface);border-right:1px solid var(--border);transition:left 0.25s ease;z-index:50;display:flex;flex-direction:column;padding:18px 14px}
.drawer.open{left:0}
.drawer-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px;padding:0 4px}
.new-chat-btn{width:100%;padding:11px 14px;border-radius:11px;background:#fff;border:none;color:#000;font-weight:700;font-size:13px;cursor:pointer;margin-bottom:16px}
.nav-label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.8px;margin:12px 8px 6px}
.nav-item{display:flex;align-items:center;gap:10px;padding:11px 12px;border-radius:10px;cursor:pointer;font-size:13.5px;color:var(--text)}
.nav-item:hover{background:var(--surface-2)}
.drawer-footer{margin-top:auto;padding-top:12px;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:4px}
.chat-wrap{flex:1;overflow-y:auto;padding:20px 16px}
.chat-inner{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:20px}
.welcome{margin:auto;text-align:center;max-width:540px;padding:28px 10px}
.welcome h1{font-size:25px;font-weight:700;margin-bottom:8px;letter-spacing:-0.5px}
.welcome p{font-size:14px;color:var(--muted);margin-bottom:24px;line-height:1.55}
.chips{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left}
@media(max-width:520px){.chips{grid-template-columns:1fr}}
.chip{background:var(--surface);border:1px solid var(--border);padding:14px 15px;border-radius:13px;cursor:pointer}
.chip:hover{border-color:#fff;background:var(--surface-2)}
.chip-title{font-size:13px;font-weight:600;margin-bottom:3px}
.chip-sub{font-size:11.5px;color:var(--muted)}
.msg{display:flex;flex-direction:column}
.msg.user{align-items:flex-end}
.msg.user .bubble{background:var(--surface-2);border:1px solid var(--border);padding:11px 15px;border-radius:18px 18px 4px 18px;max-width:85%;font-size:14px;line-height:1.55;word-break:break-word}
.msg.user img.att-img{max-width:200px;max-height:200px;border-radius:12px;margin-bottom:8px;display:block;border:1px solid var(--border)}
.msg.user .att-badge{display:inline-block;background:#262626;font-size:11.5px;padding:4px 9px;border-radius:7px;margin-bottom:6px}
.msg.ai{align-items:flex-start}
.msg.ai .bubble{width:100%;font-size:14.5px;line-height:1.68;color:#f4f4f5}
.msg.ai h1,.msg.ai h2,.msg.ai h3{margin:16px 0 8px;font-weight:700;color:#fff}
.msg.ai h1{font-size:19px}.msg.ai h2{font-size:16.5px}.msg.ai h3{font-size:15px}
.msg.ai p{margin-bottom:10px}
.msg.ai ul,.msg.ai ol{margin:8px 0 12px 20px}
.msg.ai li{margin-bottom:5px}
.msg.ai code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--surface-2);padding:2px 6px;border-radius:5px;font-size:12.5px;border:1px solid var(--border)}
.msg.ai pre{background:var(--surface);border:1px solid var(--border);border-radius:11px;padding:12px;overflow-x:auto;margin:10px 0}
.msg.ai pre code{background:none;padding:0;border:none;color:#e4e4e7}
.msg-actions{display:flex;gap:8px;margin-top:8px}
.act-btn{background:var(--surface);border:1px solid var(--border);color:var(--muted);padding:5px 10px;border-radius:8px;font-size:11.5px;cursor:pointer}
.act-btn:hover{color:#fff;border-color:#fff}
.table-box{margin:12px 0;border:1px solid var(--border);border-radius:11px;overflow:hidden;background:var(--surface)}
.table-scroll{overflow-x:auto}
.msg.ai table{width:100%;border-collapse:collapse;font-size:13px}
.msg.ai th{background:var(--surface-2);text-align:left;padding:9px 12px;font-weight:600;border-bottom:1px solid var(--border);white-space:nowrap}
.msg.ai td{padding:8px 12px;border-bottom:1px solid var(--border);white-space:nowrap;color:#e4e4e7}
.msg.ai tr:last-child td{border-bottom:none}
.table-bar{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:#090909;border-top:1px solid var(--border)}
.dl-btn{background:#fff;color:#000;border:none;padding:6px 12px;border-radius:7px;font-size:12px;font-weight:700;cursor:pointer}
.composer-wrap{padding:10px 16px 14px;background:var(--bg);border-top:1px solid var(--border);flex-shrink:0}
.composer{max-width:760px;margin:0 auto;background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:7px 9px;display:flex;flex-direction:column;gap:6px}
.composer:focus-within{border-color:#52525b}
.preview-bar{display:none;align-items:center;gap:8px;padding:5px 8px;background:var(--surface-2);border-radius:10px;font-size:12px}
.preview-bar.show{display:flex}
.preview-bar img{width:34px;height:34px;object-fit:cover;border-radius:6px}
.input-row{display:flex;align-items:flex-end;gap:8px}
.attach-btn{width:36px;height:36px;border-radius:50%;border:1px solid var(--border);background:var(--surface-2);color:#fff;font-size:19px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
textarea{flex:1;background:transparent;border:none;color:#fff;font-family:inherit;font-size:14.5px;line-height:1.45;resize:none;max-height:130px;padding:7px 4px;outline:none}
.action-btn{width:36px;height:36px;border-radius:50%;border:none;background:#fff;color:#000;font-weight:700;font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.action-btn:disabled{opacity:0.4;cursor:not-allowed}
.voice-overlay{position:fixed;inset:0;background:#000;z-index:90;display:none;flex-direction:column;justify-content:space-between;padding:24px 20px 36px;text-align:center}
.voice-overlay.show{display:flex}
.voice-top{display:flex;justify-content:space-between;align-items:center}
.voice-status{font-size:14px;color:var(--muted);font-weight:500}
.voice-center{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:28px;margin:auto}
.voice-orb{width:170px;height:170px;border-radius:50%;border:2px solid rgba(255,255,255,0.85);box-shadow:0 0 40px rgba(255,255,255,0.22),inset 0 0 30px rgba(255,255,255,0.15);display:flex;align-items:center;justify-content:center;transition:transform 0.2s}
.voice-orb.listening{animation:orbPulse 1.4s infinite ease-in-out}
.voice-orb.speaking{animation:orbSpeak 0.7s infinite alternate ease-in-out;box-shadow:0 0 60px rgba(255,255,255,0.45)}
@keyframes orbPulse{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}
@keyframes orbSpeak{0%{transform:scale(0.96)}100%{transform:scale(1.12)}}
.voice-transcript{font-size:18px;font-weight:600;max-width:480px;line-height:1.45;min-height:52px;padding:0 12px}
.voice-controls{display:flex;justify-content:center;align-items:center;gap:28px}
.v-ctrl-btn{width:56px;height:56px;border-radius:50%;border:1px solid var(--border);background:var(--surface-2);color:#fff;font-size:20px;cursor:pointer;display:flex;align-items:center;justify-content:center}
.v-ctrl-btn.primary{width:68px;height:68px;background:#fff;color:#000;border:none;font-size:24px}
.modal{position:fixed;inset:0;background:rgba(0,0,0,0.82);display:none;align-items:center;justify-content:center;z-index:70;padding:16px}
.modal.show{display:flex}
.modal-card{background:var(--surface);border:1px solid var(--border);border-radius:18px;width:100%;max-width:460px;padding:20px;max-height:86dvh;overflow-y:auto}
.modal-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.modal-hdr h3{font-size:16px;font-weight:700}
.close-x{background:none;border:none;color:var(--muted);font-size:20px;cursor:pointer}
.field{margin-bottom:12px}
.field label{display:block;font-size:12px;color:var(--muted);margin-bottom:5px}
.field input,.field select{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:#000;color:#fff;font-size:13px;outline:none}
.primary-btn{width:100%;padding:11px;border-radius:10px;border:none;background:#fff;color:#000;font-weight:700;font-size:14px;cursor:pointer;margin-top:6px}
.plans{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}
.plan-card{background:#000;border:1px solid var(--border);border-radius:12px;padding:10px 8px;text-align:center;cursor:pointer}
.plan-card.active{border-color:#fff;background:var(--surface-2)}
.plan-name{font-size:12.5px;font-weight:700;margin-bottom:3px}
.plan-price{font-size:11px;color:#d4d4d8;margin-bottom:4px}
.plan-desc{font-size:10px;color:var(--muted);line-height:1.3}
.mem-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 11px;background:#000;border:1px solid var(--border);border-radius:9px;margin-bottom:8px;font-size:12.5px}
.del-mem{background:none;border:none;color:#f87171;cursor:pointer;font-size:12px;font-weight:600}
.pulse-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#fff;margin-right:6px;animation:orbPulse 1s infinite}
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
  <button class="new-chat-btn" id="uiNewChat" onclick="newChat()">+ New Chat</button>
  <div class="nav-label">Menu</div>
  <div class="nav-item" id="uiMemNav" onclick="openMemory()">Memory Store</div>
  <div class="nav-item" id="uiProfNav" onclick="openProfile()">Profile & Photo</div>
  <div class="nav-item" id="uiSetNav" onclick="openSettings()">Settings & Plans</div>
  <div class="drawer-footer">
    <div id="projBadge">Project: General</div>
    <div id="langBadge">Language: English</div>
  </div>
</aside>

<main class="chat-wrap" id="chatWrap">
  <div class="chat-inner" id="chatInner">
    <div class="welcome" id="welcomeScreen">
      <h1 id="uiWelcomeTitle">What are we building today?</h1>
      <p id="uiWelcomeSub">Upload documents or images, start a voice conversation, or export Excel spreadsheets.</p>
      <div class="chips">
        <div class="chip" onclick="usePrompt('Build an Excel-ready CRM table for a fleet business with formulas')">
          <div class="chip-title">Excel CRM Template</div>
          <div class="chip-sub">Contacts, pipeline & formulas</div>
        </div>
        <div class="chip" onclick="usePrompt('Analyze the Electric Vehicle market opportunity for commercial fleets')">
          <div class="chip-title">EV Market Analysis</div>
          <div class="chip-sub">TCO, charging & fleet strategy</div>
        </div>
        <div class="chip" onclick="usePrompt('Create a monthly cashflow and expense tracker table with formulas')">
          <div class="chip-title">Financial Tracker</div>
          <div class="chip-sub">Exportable spreadsheet</div>
        </div>
        <div class="chip" onclick="usePrompt('Draft a crisp B2B partnership proposal email')">
          <div class="chip-title">B2B Outreach Draft</div>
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
      <button class="attach-btn" onclick="document.getElementById('fileInput').click()">+</button>
      <textarea id="promptInput" rows="1" placeholder="Ask Bris AI..." onkeydown="handleKey(event)" oninput="onInputChange(this)"></textarea>
      <button class="action-btn" id="smartActionBtn" onclick="handleSmartAction()">
        <svg id="voiceIcon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round">
          <line x1="4" y1="10" x2="4" y2="14"></line>
          <line x1="8" y1="6" x2="8" y2="18"></line>
          <line x1="12" y1="3" x2="12" y2="21"></line>
          <line x1="16" y1="6" x2="16" y2="18"></line>
          <line x1="20" y1="10" x2="20" y2="14"></line>
        </svg>
        <svg id="sendIcon" style="display:none" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <line x1="12" y1="19" x2="12" y2="5"></line>
          <polyline points="5 12 12 5 19 12"></polyline>
        </svg>
      </button>
    </div>
  </div>
</div>

<div class="voice-overlay" id="voiceOverlay">
  <div class="voice-top">
    <button class="close-x" onclick="closeVoiceMode()">←</button>
    <span style="font-weight:700;font-size:15px">Bris Voice</span>
    <span id="voiceLangTag" style="font-size:12px;color:var(--muted)">English</span>
  </div>
  <div class="voice-center">
    <div class="voice-status" id="voiceStatus">Go ahead, I'm listening...</div>
    <div class="voice-orb listening" id="voiceOrb">
      <svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round">
        <line x1="4" y1="10" x2="4" y2="14"></line>
        <line x1="8" y1="6" x2="8" y2="18"></line>
        <line x1="12" y1="3" x2="12" y2="21"></line>
        <line x1="16" y1="6" x2="16" y2="18"></line>
        <line x1="20" y1="10" x2="20" y2="14"></line>
      </svg>
    </div>
    <div class="voice-transcript" id="voiceTranscript">Tap mic or start speaking</div>
  </div>
  <div class="voice-controls">
    <button class="v-ctrl-btn primary" onclick="restartVoiceListening()">🎙️</button>
    <button class="v-ctrl-btn" onclick="closeVoiceMode()">✕</button>
  </div>
</div>

<div class="modal" id="profileModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Profile & Workspace</h3>
      <button class="close-x" onclick="closeModals()">✕</button>
    </div>
    <div class="field"><label>Header Profile Photo (Optional)</label><input type="file" id="avatarInput" accept="image/*" onchange="handleAvatarUpload(event)"></div>
    <div class="field"><label>Full Name</label><input id="pName" placeholder="e.g. Sserugo Blair"></div>
    <div class="field"><label>Email</label><input id="pEmail" placeholder="name@company.com"></div>
    <div class="field"><label>Country</label><select id="pCountry"></select></div>
    <div class="field"><label>Active Project (isolates project memory)</label><input id="pProject" placeholder="e.g. EV Fleet CRM"></div>
    <button class="primary-btn" onclick="saveProfile()">Save Profile</button>
  </div>
</div>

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
        <div class="plan-desc">Extended replies & project memory</div>
      </div>
      <div class="plan-card" id="plan-pro" onclick="selectPlan('pro')">
        <div class="plan-name">Pro</div>
        <div class="plan-price">$29/mo</div>
        <div class="plan-desc">Max context & deep analysis</div>
      </div>
    </div>
    <div class="field">
      <label>Typography / Letter Style</label>
      <select id="sFont" onchange="applyFont(this.value)">
        <option value="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">Clean Sans (Default)</option>
        <option value="'Georgia', 'Times New Roman', serif">Classic Editorial Serif</option>
        <option value="ui-monospace, 'SFMono-Regular', Menlo, monospace">Technical Monospace</option>
        <option value="'Trebuchet MS', 'Gill Sans', sans-serif">Humanist Sans</option>
      </select>
    </div>
    <div class="field">
      <label>Language (Interface, AI Replies & Voice)</label>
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
    <button class="primary-btn" onclick="saveSettings()">Save & Apply</button>
  </div>
</div>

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
const COUNTRIES_LIST=["Afghanistan","Albania","Algeria","Andorra","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan","Bahamas","Bahrain","Bangladesh","Barbados","Belarus","Belgium","Belize","Benin","Bhutan","Bolivia","Bosnia and Herzegovina","Botswana","Brazil","Brunei","Bulgaria","Burkina Faso","Burundi","Cambodia","Cameroon","Canada","Cape Verde","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Croatia","Cuba","Cyprus","Czech Republic","Denmark","Djibouti","Dominican Republic","DR Congo","Ecuador","Egypt","El Salvador","Equatorial Guinea","Eritrea","Estonia","Eswatini","Ethiopia","Fiji","Finland","France","Gabon","Gambia","Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guyana","Haiti","Honduras","Hungary","Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy","Ivory Coast","Jamaica","Japan","Jordan","Kazakhstan","Kenya","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho","Liberia","Libya","Lithuania","Luxembourg","Madagascar","Malawi","Malaysia","Maldives","Mali","Malta","Mauritania","Mauritius","Mexico","Moldova","Monaco","Mongolia","Montenegro","Morocco","Mozambique","Myanmar","Namibia","Nepal","Netherlands","New Zealand","Nicaragua","Niger","Nigeria","North Macedonia","Norway","Oman","Pakistan","Palestine","Panama","Papua New Guinea","Paraguay","Peru","Philippines","Poland","Portugal","Qatar","Romania","Russia","Rwanda","Saudi Arabia","Senegal","Serbia","Seychelles","Sierra Leone","Singapore","Slovakia","Slovenia","Somalia","South Africa","South Korea","South Sudan","Spain","Sri Lanka","Sudan","Suriname","Sweden","Switzerland","Syria","Taiwan","Tajikistan","Tanzania","Thailand","Togo","Trinidad and Tobago","Tunisia","Turkey","Turkmenistan","Uganda","Ukraine","United Arab Emirates","United Kingdom","United States","Uruguay","Uzbekistan","Venezuela","Vietnam","Yemen","Zambia","Zimbabwe"];

const UI_STRINGS={
  English:{welcome:"What are we building today?",sub:"Upload documents or images, start a voice conversation, or export Excel spreadsheets.",placeholder:"Ask Bris AI...",newChat:"+ New Chat",mem:"Memory Store",prof:"Profile & Photo",set:"Settings & Plans",speechCode:"en-US"},
  Swahili:{welcome:"Tunajenga nini leo?",sub:"Pakia hati au picha, anza mazungumzo ya sauti, au pakua majedwali ya Excel.",placeholder:"Uliza Bris AI...",newChat:"+ Mazungumzo Mapya",mem:"Kumbukumbu",prof:"Wasifu na Picha",set:"Mipangilio na Vifurushi",speechCode:"sw-KE"},
  Luganda:{welcome:"Tukola ki leero?",sub:"Teekako ebiwandiiko oba ebifaananyi, yogera mu ddoboozi, oba funa empapula za Excel.",placeholder:"Buuza Bris AI...",newChat:"+ Emboozi Empya",mem:"Ebikuumiddwa",prof:"Ebikukwatako",set:"Entegeka",speechCode:"en-UG"},
  French:{welcome:"Que construisons-nous aujourd'hui ?",sub:"Importez des documents ou images, parlez à l'IA ou exportez des tableaux Excel.",placeholder:"Demandez à Bris AI...",newChat:"+ Nouvelle discussion",mem:"Mémoire",prof:"Profil et photo",set:"Paramètres et forfaits",speechCode:"fr-FR"},
  Arabic:{welcome:"ماذا نبني اليوم؟",sub:"ارفع المستندات أو الصور، أو ابدأ محادثة صوتية، أو صدّر جداول Excel.",placeholder:"اسأل Bris AI...",newChat:"+ محادثة جديدة",mem:"الذاكرة",prof:"الملف الشخصي",set:"الإعدادات والخطط",speechCode:"ar-SA"},
  Spanish:{welcome:"¿Qué vamos a construir hoy?",sub:"Sube documentos o imágenes, inicia una conversación de voz o exporta hojas de Excel.",placeholder:"Pregunta a Bris AI...",newChat:"+ Nuevo chat",mem:"Memoria",prof:"Perfil y foto",set:"Ajustes y planes",speechCode:"es-ES"},
  German:{welcome:"Was bauen wir heute?",sub:"Lade Dokumente oder Bilder hoch, starte ein Sprachgespräch oder exportiere Excel-Tabellen.",placeholder:"Frage Bris AI...",newChat:"+ Neuer Chat",mem:"Speicher",prof:"Profil & Foto",set:"Einstellungen & Pläne",speechCode:"de-DE"},
  Portuguese:{welcome:"O que vamos construir hoje?",sub:"Envie documentos ou imagens, inicie uma conversa por voz ou exporte planilhas Excel.",placeholder:"Pergunte ao Bris AI...",newChat:"+ Novo chat",mem:"Memória",prof:"Perfil e foto",set:"Configurações e planos",speechCode:"pt-PT"},
  Chinese:{welcome:"今天我们要构建什么？",sub:"上传文档或图片，开启语音对话，或导出 Excel 电子表格。",placeholder:"询问 Bris AI...",newChat:"+ 新对话",mem:"记忆库",prof:"个人资料与头像",set:"设置与订阅",speechCode:"zh-CN"},
  Hindi:{welcome:"आज हम क्या बना रहे हैं?",sub:"दस्तावेज़ या चित्र अपलोड करें, वॉयस बातचीत शुरू करें, या Excel शीट निर्यात करें।",placeholder:"Bris AI से पूछें...",newChat:"+ नई चैट",mem:"मेमोरी स्टोर",prof:"प्रोफ़ाइल और फ़ोटो",set:"सेटिंग्स और प्लान",speechCode:"hi-IN"}
};

const sid=localStorage.getItem("bris_sid")||("u_"+Math.random().toString(36).slice(2,11));
localStorage.setItem("bris_sid",sid);
let tier=localStorage.getItem("bris_tier")||"free";
let currentLang=localStorage.getItem("bris_lang")||"English";
let attachedFile=null,isStreaming=false,voiceActive=false,recognition=null;

function populateCountries(){
  document.getElementById("pCountry").innerHTML=`<option value="">Select Country...</option>`+COUNTRIES_LIST.map(c=>`<option value="${c}">${c}</option>`).join("");
}
function applyFont(v){document.documentElement.style.setProperty("--font-main",v);localStorage.setItem("bris_font",v)}
function applyLanguageUI(lang){
  currentLang=lang;
  const t=UI_STRINGS[lang]||UI_STRINGS.English;
  const wt=document.getElementById("uiWelcomeTitle"),ws=document.getElementById("uiWelcomeSub");
  if(wt)wt.textContent=t.welcome;if(ws)ws.textContent=t.sub;
  document.getElementById("promptInput").placeholder=t.placeholder;
  document.getElementById("uiNewChat").textContent=t.newChat;
  document.getElementById("uiMemNav").textContent=t.mem;
  document.getElementById("uiProfNav").textContent=t.prof;
  document.getElementById("uiSetNav").textContent=t.set;
  document.getElementById("langBadge").textContent="Language: "+lang;
  document.getElementById("voiceLangTag").textContent=lang;
}
function initUI(){
  populateCountries();
  const sf=localStorage.getItem("bris_font");
  if(sf){applyFont(sf);document.getElementById("sFont").value=sf}
  const sn=localStorage.getItem("bris_name"),sa=localStorage.getItem("bris_avatar"),sp=localStorage.getItem("bris_project"),sl=localStorage.getItem("bris_lang")||"English";
  if(sn){document.getElementById("userName").textContent=sn.split(" ")[0];document.getElementById("userAv").textContent=sn[0].toUpperCase()}
  if(sa){document.getElementById("userAv").innerHTML=`<img src="${sa}" alt="av">`}
  if(sp){document.getElementById("projBadge").textContent="Project: "+sp}
  applyLanguageUI(sl);updateTierUI();updateSmartButton();
}
function updateTierUI(){
  const b=document.getElementById("tierBtn");
  b.textContent=tier.charAt(0).toUpperCase()+tier.slice(1);
  b.classList.toggle("pro",tier==="pro"||tier==="standard");
  document.querySelectorAll(".plan-card").forEach(el=>el.classList.remove("active"));
  const ac=document.getElementById("plan-"+tier);if(ac)ac.classList.add("active");
}
function selectPlan(p){tier=p;localStorage.setItem("bris_tier",p);updateTierUI()}
function toggleDrawer(){document.getElementById("drawer").classList.toggle("open");document.getElementById("overlay").classList.toggle("show")}
function closeModals(){document.querySelectorAll(".modal").forEach(m=>m.classList.remove("show"))}
function onInputChange(el){el.style.height="auto";el.style.height=Math.min(el.scrollHeight,130)+"px";updateSmartButton()}
function updateSmartButton(){
  const has=document.getElementById("promptInput").value.trim().length>0||Boolean(attachedFile);
  document.getElementById("voiceIcon").style.display=has?"none":"block";
  document.getElementById("sendIcon").style.display=has?"block":"none";
}
function handleSmartAction(){
  if(document.getElementById("promptInput").value.trim().length>0||attachedFile)sendMessage();
  else openVoiceMode();
}
function handleKey(e){if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();if(document.getElementById("promptInput").value.trim()||attachedFile)sendMessage()}}
function usePrompt(t){const i=document.getElementById("promptInput");i.value=t;onInputChange(i);sendMessage()}

function openVoiceMode(){
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!SR){alert("Voice conversation requires Chrome, Edge, or Safari.");return}
  voiceActive=true;document.getElementById("voiceOverlay").classList.add("show");startVoiceListening();
}
function closeVoiceMode(){
  voiceActive=false;
  if(recognition){try{recognition.stop()}catch(e){}recognition=null}
  if("speechSynthesis"in window)window.speechSynthesis.cancel();
  document.getElementById("voiceOverlay").classList.remove("show");
}
function restartVoiceListening(){if("speechSynthesis"in window)window.speechSynthesis.cancel();startVoiceListening()}
function startVoiceListening(){
  if(!voiceActive)return;
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(recognition){try{recognition.stop()}catch(e){}}
  const orb=document.getElementById("voiceOrb"),st=document.getElementById("voiceStatus"),tb=document.getElementById("voiceTranscript");
  orb.className="voice-orb listening";st.textContent="Go ahead, I'm listening...";tb.textContent="";
  recognition=new SR();
  recognition.lang=(UI_STRINGS[currentLang]||UI_STRINGS.English).speechCode;
  recognition.interimResults=true;recognition.continuous=false;
  let fin="";
  recognition.onresult=(ev)=>{
    let inter="";
    for(let i=ev.resultIndex;i<ev.results.length;i++){
      if(ev.results[i].isFinal)fin+=ev.results[i][0].transcript;
      else inter+=ev.results[i][0].transcript;
    }
    tb.textContent=fin||inter;
  };
  recognition.onend=()=>{
    if(!voiceActive)return;
    const sp=(fin||tb.textContent).trim();
    if(sp)sendVoiceQuery(sp);
    else{st.textContent="Tap mic to speak";orb.className="voice-orb"}
  };
  recognition.onerror=()=>{st.textContent="Tap mic to try again";orb.className="voice-orb"};
  recognition.start();
}
async function sendVoiceQuery(spoken){
  const orb=document.getElementById("voiceOrb"),st=document.getElementById("voiceStatus"),tb=document.getElementById("voiceTranscript");
  orb.className="voice-orb";st.textContent="Thinking...";appendUserMsg(spoken,null);
  const aiDiv=createAIMsg(),aiB=aiDiv.querySelector(".bubble");let raw="";
  try{
    const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,q:spoken,tier,lang:currentLang,voice_mode:true})});
    const rd=res.body.getReader(),dec=new TextDecoder();
    while(true){
      const{value,done}=await rd.read();if(done)break;
      for(const line of dec.decode(value,{stream:true}).split("\n")){
        if(!line.startsWith("data:"))continue;
        const p=line.slice(5).trim();if(p==="[DONE]")continue;
        try{const j=JSON.parse(p);if(j.t){raw+=j.t;aiB.innerHTML=renderMarkdown(raw)}}catch(e){}
      }
    }
    enhanceRenderedContent(aiDiv,raw);
    if(voiceActive&&"speechSynthesis"in window){
      st.textContent="Speaking...";orb.className="voice-orb speaking";tb.textContent=raw;
      const u=new SpeechSynthesisUtterance(raw);
      u.lang=(UI_STRINGS[currentLang]||UI_STRINGS.English).speechCode;
      u.onend=()=>{if(voiceActive)startVoiceListening()};
      window.speechSynthesis.speak(u);
    }
  }catch(e){st.textContent="Connection error"}
}
function speakText(text,btn){
  if(!("speechSynthesis"in window))return;
  if(window.speechSynthesis.speaking){window.speechSynthesis.cancel();btn.textContent="Listen";return}
  const u=new SpeechSynthesisUtterance(text.replace(/[#*`|>_-]/g," "));
  u.lang=(UI_STRINGS[currentLang]||UI_STRINGS.English).speechCode;
  btn.textContent="Stop";u.onend=()=>{btn.textContent="Listen"};
  window.speechSynthesis.speak(u);
}
function escapeHtml(s){return s.replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]))}
function renderMarkdown(md){
  let h=escapeHtml(md);
  h=h.replace(/```(\w*)\n([\s\S]*?)```/g,(_,l,c)=>`<pre><code>${c.trim()}</code></pre>`);
  h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
  h=h.replace(/((?:\|.*\|\n?)+)/g,(blk)=>{
    const ls=blk.trim().split("\n").map(l=>l.trim()).filter(Boolean);
    if(ls.length<2||!ls[1].includes("---"))return blk;
    const pr=(r)=>r.replace(/^\||\|$/g,"").split("|").map(c=>c.trim());
    const hd=pr(ls[0]),rw=ls.slice(2).map(pr);
    let t="<table><thead><tr>"+hd.map(x=>`<th>${x}</th>`).join("")+"</tr></thead><tbody>";
    rw.forEach(r=>{t+="<tr>"+r.map(c=>`<td>${c}</td>`).join("")+"</tr>"});
    return t+"</tbody></table>";
  });
  h=h.replace(/^### (.*)$/gm,'<h3>$1</h3>').replace(/^## (.*)$/gm,'<h2>$1</h2>').replace(/^# (.*)$/gm,'<h1>$1</h1>');
  h=h.replace(/\*\*(.*?)\*\*/g,'<strong>$1</strong>').replace(/\*(.*?)\*/g,'<em>$1</em>');
  h=h.replace(/^\s*[-*]\s+(.*)$/gm,'<li>$1</li>').replace(/(<li>.*<\/li>\n?)+/g,'<ul>$&</ul>');
  return`<p>${h.replace(/\n{2,}/g,'</p><p>').replace(/\n/g,'<br>')}</p>`;
}
document.getElementById("fileInput").addEventListener("change",function(e){
  const f=e.target.files[0];if(!f)return;
  const r=new FileReader();
  r.onload=function(){
    const isImg=f.type.startsWith("image/");
    attachedFile={name:f.name,b64:r.result.split(",")[1],isImg,previewUrl:isImg?r.result:null};
    document.getElementById("previewName").textContent=f.name;
    const pi=document.getElementById("previewImg");
    if(isImg){pi.src=r.result;pi.style.display="block"}else pi.style.display="none";
    document.getElementById("previewBar").classList.add("show");updateSmartButton();
  };
  r.readAsDataURL(f);
});
function clearFile(){attachedFile=null;document.getElementById("fileInput").value="";document.getElementById("previewBar").classList.remove("show");updateSmartButton()}
function appendUserMsg(text,f){
  const w=document.getElementById("welcomeScreen");if(w)w.remove();
  const d=document.createElement("div");d.className="msg user";
  let mh="";
  if(f)mh=f.isImg&&f.previewUrl?`<img class="att-img" src="${f.previewUrl}">`:`<div class="att-badge">${escapeHtml(f.name)}</div>`;
  d.innerHTML=`<div class="bubble">${mh}<div>${escapeHtml(text)}</div></div>`;
  document.getElementById("chatInner").appendChild(d);scrollBottom();
}
function createAIMsg(){
  const d=document.createElement("div");d.className="msg ai";
  d.innerHTML=`<div class="bubble"><span class="pulse-dot"></span><span style="color:var(--muted)">Thinking...</span></div>`;
  document.getElementById("chatInner").appendChild(d);scrollBottom();return d;
}
function enhanceRenderedContent(div,raw){
  div.querySelector(".bubble").querySelectorAll("table").forEach((tbl,idx)=>{
    if(tbl.parentElement.classList.contains("table-scroll"))return;
    const box=document.createElement("div");box.className="table-box";
    const sc=document.createElement("div");sc.className="table-scroll";
    tbl.parentNode.insertBefore(box,tbl);sc.appendChild(tbl);box.appendChild(sc);
    const bar=document.createElement("div");bar.className="table-bar";
    bar.innerHTML=`<span style="font-size:11px;color:var(--muted)">Spreadsheet Table</span>`;
    const btn=document.createElement("button");btn.className="dl-btn";btn.textContent="Export .csv / Excel";
    btn.onclick=()=>exportTableCSV(tbl,`bris_sheet_${idx+1}.csv`);
    bar.appendChild(btn);box.appendChild(bar);
  });
  const acts=document.createElement("div");acts.className="msg-actions";
  const sb=document.createElement("button");sb.className="act-btn";sb.textContent="Listen";sb.onclick=()=>speakText(raw,sb);
  const cb=document.createElement("button");cb.className="act-btn";cb.textContent="Copy";
  cb.onclick=()=>{navigator.clipboard.writeText(raw);cb.textContent="Copied";setTimeout(()=>cb.textContent="Copy",1500)};
  acts.appendChild(sb);acts.appendChild(cb);div.appendChild(acts);
}
function exportTableCSV(tbl,fn){
  const rows=Array.from(tbl.querySelectorAll("tr")).map(tr=>Array.from(tr.querySelectorAll("th,td")).map(td=>`"${td.innerText.replace(/"/g,'""')}"`).join(",")).join("\n");
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\uFEFF"+rows],{type:"text/csv;charset=utf-8;"}));a.download=fn;a.click();
}
function scrollBottom(){const w=document.getElementById("chatWrap");w.scrollTop=w.scrollHeight}
async function sendMessage(){
  if(isStreaming)return;
  const inp=document.getElementById("promptInput"),q=inp.value.trim();
  if(!q&&!attachedFile)return;
  const cf=attachedFile;appendUserMsg(q||"Analyze this file",cf);
  inp.value="";inp.style.height="auto";clearFile();
  isStreaming=true;document.getElementById("smartActionBtn").disabled=true;
  const aiDiv=createAIMsg(),aiB=aiDiv.querySelector(".bubble");let raw="";
  try{
    const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,q:q||"Analyze this attachment",tier,lang:currentLang,file_b64:cf?cf.b64:"",filename:cf?cf.name:""})});
    const rd=res.body.getReader(),dec=new TextDecoder();
    while(true){
      const{value,done}=await rd.read();if(done)break;
      for(const line of dec.decode(value,{stream:true}).split("\n")){
        if(!line.startsWith("data:"))continue;
        const p=line.slice(5).trim();if(p==="[DONE]")continue;
        try{const j=JSON.parse(p);if(j.t){raw+=j.t;aiB.innerHTML=renderMarkdown(raw);scrollBottom()}}catch(e){}
      }
    }
    enhanceRenderedContent(aiDiv,raw);
  }catch(e){aiB.innerHTML=`<span style="color:#f87171">Network error. Try again.</span>`}
  finally{isStreaming=false;document.getElementById("smartActionBtn").disabled=false;updateSmartButton();scrollBottom()}
}
async function newChat(){await fetch("/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid})});location.reload()}
function handleAvatarUpload(e){
  const f=e.target.files[0];if(!f)return;
  const r=new FileReader();r.onload=()=>{localStorage.setItem("bris_avatar",r.result);document.getElementById
