import os, json, base64, datetime
from io import BytesIO
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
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
        return "\n".join(f"{i}. {x.get('title','')} - {x.get('body','')[:240]}" for i, x in enumerate(r or [], 1))
    except Exception:
        return ""


def read_file(fn, raw):
    n = fn.lower()
    try:
        if n.endswith(".pdf"):
            from pypdf import PdfReader
            rd = PdfReader(BytesIO(raw))
            return "\n".join(f"P{i+1}: {p.extract_text() or ''}" for i, p in enumerate(rd.pages[:20]))[:12000]
        if n.endswith(".docx"):
            from docx import Document
            d = Document(BytesIO(raw))
            return "\n".join(p.text for p in d.paragraphs[:120] if p.text.strip())[:10000]
        if n.endswith((".txt", ".csv", ".md", ".json")):
            return raw.decode("utf-8", errors="ignore")[:10000]
        return f"[Attached file: {fn}]"
    except Exception:
        return ""


def get_s(sid):
    d = db.get(f"session:{sid}")
    s = json.loads(d) if d else {"messages": [], "country": "", "name": "", "email": "", "lang": "English", "project": "", "tier": "free"}
    s["sid"] = sid
    return s


def save_s(sid, s):
    s["messages"] = s["messages"][-50:]
    db.set(f"session:{sid}", json.dumps(s))


def get_mem(sid, pool="shared"):
    d = db.get(f"mem:{sid}:{pool}")
    return json.loads(d) if d else []


def save_mem(sid, pool, entries):
    db.set(f"mem:{sid}:{pool}", json.dumps(entries))


def extract_facts(sid, q, reply):
    try:
        m = "openai/gpt-oss-20b" if (not LIVE_MODELS or "openai/gpt-oss-20b" in LIVE_MODELS) else PRIMARY
        r = client.chat.completions.create(
            model=m, max_tokens=160, temperature=0,
            messages=[
                {"role": "system", "content": f'Date: {TODAY}. Extract 0-2 user facts as JSON [{{"fact":"...","cat":"role|preference|project|location|other"}}]. Never store IDs/passwords/politics/religion. Return [] if none.'},
                {"role": "user", "content": f"Q: {q[:350]}\nA: {reply[:350]}"}
            ]
        )
        txt = r.choices[0].message.content.strip()
        if txt.startswith("["):
            facts = json.loads(txt)
            s = get_s(sid)
            pool = f"proj:{s['project']}" if s.get("project") else "shared"
            cur = get_mem(sid, pool)
            for f in facts:
                if f.get("fact") and f.get("cat") not in {"government_id", "passport", "ssn", "politics", "religion"}:
                    if not any(f["fact"].lower() in e["fact"].lower() for e in cur):
                        cur.append({"fact": f["fact"], "cat": f.get("cat", "other"), "ts": TODAY})
            save_mem(sid, pool, cur[-30:])
    except Exception:
        pass


def build_system(s, req_lang="", voice=False):
    sid = s.get("sid", "default")
    mem = (get_mem(sid, f"proj:{s['project']}") if s.get("project") else []) + get_mem(sid, "shared")
    mem_txt = "\n".join(f"- {e['fact']}" for e in mem[:10])
    lang = req_lang or s.get("lang") or "English"
    v_rule = (
        "VOICE MODE: Reply conversationally in 2-4 natural sentences with NO markdown, asterisks, or tables."
        if voice else
        "Write complete, well-structured Markdown directly. NEVER tell users to copy-paste into Word/Notepad and NEVER generate fake data: base64 download links—the interface already provides one-click PDF, Word, and Excel export buttons below every message."
    )
    return f"""Current date: {TODAY}. You are Bris AI, a crisp, executive-grade assistant.
User: {s.get('name') or 'User'} | Country: {s.get('country') or 'Unknown'} | Language: {lang} | Plan: {(s.get('tier') or 'free').upper()} | Project: {s.get('project') or 'General'}
Memory:\n{mem_txt or '(none)'}
RULES:
1. MANDATORY LANGUAGE: Write your ENTIRE reply in {lang}, even if the user writes in English.
2. Match user energy. Short greeting = one crisp sentence. Complex ask = deep, structured analysis.
3. Never say "As an AI", "Great question", or apologize for file generation limits.
4. {v_rule}
5. Localize currency, laws, and examples to {s.get('country') or 'the user context'}."""


def stream_reply(sid, q, tier, fc="", img_b64="", req_lang="", voice=False, truncate_at=-1):
    s = get_s(sid)
    s["tier"] = tier
    if req_lang:
        s["lang"] = req_lang
    if isinstance(truncate_at, int) and truncate_at >= 0:
        s["messages"] = s["messages"][:truncate_at]

    s["messages"].append({"role": "user", "content": f"[Attachment] {q}".strip() if (img_b64 or fc) else q})

    ctx = f"Document:\n{fc[:7000]}\n\n" if fc else ""
    cq = q.lower().strip().rstrip("?.!")
    if not img_b64 and not fc and len(cq.split()) > 4 and cq not in {"what do you see", "do it", "cool", "ok", "okay", "continue"}:
        sr = search(q)
        if sr:
            ctx += f"Web search:\n{sr}\n\n"

    msgs = [{"role": "system", "content": build_system(s, req_lang, voice)}] + s["messages"][-13:-1]
    if img_b64:
        msgs.append({"role": "user", "content": [{"type": "text", "text": ctx + (q or "Analyze this image.")}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}]})
    else:
        msgs.append({"role": "user", "content": (ctx + q) if ctx else q})

    mt = 8192 if tier == "pro" else (5120 if tier == "standard" else 3072)
    candidates = [VISION_MODEL] if img_b64 else ([PRIMARY] + FALLBACK)
    if LIVE_MODELS:
        candidates = [m for m in candidates if m in LIVE_MODELS] or list(LIVE_MODELS)[:3]

    full, err = "", "No models available"
    for model in candidates:
        try:
            stream = client.chat.completions.create(model=model, max_tokens=mt, temperature=0.5, messages=msgs, stream=True)
            for chunk in stream:
                d = chunk.choices[0].delta.content if chunk.choices else None
                if d:
                    full += d
                    yield f"data:{json.dumps({'t': d})}\n\n"
            if full:
                break
        except Exception as e:
            err, full = str(e), ""
            continue

    if not full:
        full = f"Error: {err}"
        yield f"data:{json.dumps({'t': full})}\n\n"

    yield "data:[DONE]\n\n"
    s["messages"].append({"role": "assistant", "content": full})
    save_s(sid, s)
    extract_facts(sid, q, full)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "models": list(LIVE_MODELS)}


@app.get("/manifest.json")
def manifest():
    return JSONResponse({
        "name": "Bris AI",
        "short_name": "Bris AI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#000000",
        "theme_color": "#000000",
        "description": "High-precision AI workspace for analysis, voice, and documents."
    })


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.post("/ask")
async def ask(request: Request):
    b = await request.json()
    fc, img = "", ""
    if b.get("file_b64"):
        try:
            raw = base64.b64decode(b["file_b64"])
            fn = b.get("filename", "file")
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                img = b["file_b64"]
            else:
                fc = read_file(fn, raw)
        except Exception:
            fc = "[Decode error]"
    return StreamingResponse(
        stream_reply(
            b.get("sid", "default"),
            b.get("q", ""),
            b.get("tier", "free"),
            fc,
            img,
            b.get("lang", ""),
            bool(b.get("voice_mode", False)),
            b.get("truncate_at", -1)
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
    s = get_s(b.get("sid", "default"))
    s["messages"] = []
    save_s(b.get("sid", "default"), s)
    return {"ok": True}


@app.post("/memory")
async def memory(request: Request):
    b = await request.json()
    sid = b.get("sid", "default")
    proj = get_s(sid).get("project") or "general"
    return {"shared": get_mem(sid, "shared"), "project": get_mem(sid, f"proj:{proj}"), "project_name": proj}


@app.post("/mem-edit")
async def mem_edit(request: Request):
    b = await request.json()
    sid, pool = b.get("sid", "default"), b.get("pool", "shared")
    entries = [e for e in get_mem(sid, pool) if e["fact"] != b.get("fact")]
    save_mem(sid, pool, entries)
    return {"ok": True}


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="theme-color" content="#000000"><link rel="manifest" href="/manifest.json"><title>Bris AI</title>
<style>
:root{--bg:#000;--s1:#0c0c0c;--s2:#171717;--bd:#262626;--tx:#fff;--mu:#8e8e93;--fn:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
*{margin:0;padding:0;box-sizing:border-box}html,body{height:100dvh;overflow:hidden;font-family:var(--fn);background:var(--bg);color:var(--tx)}body{display:flex;flex-direction:column}
.hdr{height:56px;background:#000;border-bottom:1px solid var(--bd);padding:0 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0}
.hl,.hr,.br{display:flex;align-items:center;gap:9px}.mb{background:none;border:none;color:#fff;font-size:20px;cursor:pointer;padding:6px}
.bi{width:30px;height:30px;background:#fff;color:#000;border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:800}.bn{font-size:16px;font-weight:700}
.tb{padding:4px 11px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--bd);background:var(--s1);color:#fff;cursor:pointer;text-transform:capitalize}.tb.pro{background:#fff;color:#000}
.up{display:flex;align-items:center;gap:7px;padding:4px 11px 4px 5px;border-radius:99px;border:1px solid var(--bd);background:var(--s1);cursor:pointer;font-size:12px}
.av{width:23px;height:23px;border-radius:50%;background:#fff;color:#000;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;overflow:hidden}.av img{width:100%;height:100%;object-fit:cover}
.ov{position:fixed;inset:0;background:rgba(0,0,0,.82);display:none;z-index:40}.ov.show{display:block}
.dr{position:fixed;top:0;left:-290px;width:280px;height:100dvh;background:var(--s1);border-right:1px solid var(--bd);transition:left .25s;z-index:50;display:flex;flex-direction:column;padding:18px 14px}.dr.open{left:0}
.nc{width:100%;padding:11px;border-radius:11px;background:#fff;border:none;color:#000;font-weight:700;font-size:13px;cursor:pointer;margin:14px 0}
.ni{padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13.5px}.ni:hover{background:var(--s2)}
.df{margin-top:auto;padding-top:12px;border-top:1px solid var(--bd);font-size:11px;color:var(--mu);line-height:1.5}
.df a{color:#fff;text-decoration:underline;cursor:pointer;margin-right:8px}
.cw{flex:1;overflow-y:auto;padding:20px 16px}.ci{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:18px}
.wl{margin:auto;text-align:center;max-width:520px;padding:24px 8px}.wl h1{font-size:24px;margin-bottom:8px}.wl p{font-size:14px;color:var(--mu);margin-bottom:22px}
.ch{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left}@media(max-width:520px){.ch{grid-template-columns:1fr}}
.cp{background:var(--s1);border:1px solid var(--bd);padding:13px;border-radius:12px;cursor:pointer}.cp:hover{border-color:#fff;background:var(--s2)}
.msg{display:flex;flex-direction:column}.msg.user{align-items:flex-end}.msg.user .bb{background:var(--s2);border:1px solid var(--bd);padding:11px 15px;border-radius:18px 18px 4px 18px;max-width:85%;font-size:14px;line-height:1.55}
.msg.user img{max-width:190px;border-radius:10px;margin-bottom:6px;display:block}.msg.ai .bb{width:100%;font-size:14.5px;line-height:1.68;color:#f4f4f5}
.msg.ai h1,.msg.ai h2,.msg.ai h3{margin:14px 0 6px;color:#fff}.msg.ai p{margin-bottom:10px}.msg.ai ul{margin:8px 0 12px 20px}
.msg.ai code{background:var(--s2);padding:2px 6px;border-radius:5px;font-size:12.5px;border:1px solid var(--bd)}.msg.ai pre{background:var(--s1);border:1px solid var(--bd);border-radius:10px;padding:12px;overflow-x:auto;margin:10px 0}
.ma{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.ab{background:var(--s1);border:1px solid var(--bd);color:var(--mu);padding:4px 9px;border-radius:7px;font-size:11px;cursor:pointer}.ab:hover{color:#fff;border-color:#fff}
.tbx{margin:12px 0;border:1px solid var(--bd);border-radius:10px;overflow:hidden;background:var(--s1)}.tsc{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}th{background:var(--s2);text-align:left;padding:9px 12px;border-bottom:1px solid var(--bd);white-space:nowrap}td{padding:8px 12px;border-bottom:1px solid var(--bd);white-space:nowrap}
.tbar{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;border-top:1px solid var(--bd)}.dl{background:#fff;color:#000;border:none;padding:5px 11px;border-radius:7px;font-size:12px;font-weight:700;cursor:pointer}
.cmpw{padding:8px 16px 10px;border-top:1px solid var(--bd);background:#000}.cmp{max-width:760px;margin:0 auto;background:var(--s1);border:1px solid var(--bd);border-radius:22px;padding:7px 9px;display:flex;flex-direction:column;gap:6px}
.pbar{display:none;align-items:center;gap:8px;padding:5px 8px;background:var(--s2);border-radius:10px;font-size:12px}.pbar.show{display:flex}.pbar img{width:32px;height:32px;border-radius:6px;object-fit:cover}
.irow{display:flex;align-items:flex-end;gap:8px}.atb{width:36px;height:36px;border-radius:50%;border:1px solid var(--bd);background:var(--s2);color:#fff;font-size:19px;cursor:pointer;flex-shrink:0}
textarea{flex:1;background:transparent;border:none;color:#fff;font-family:inherit;font-size:14.5px;line-height:1.45;resize:none;max-height:130px;padding:7px 4px;outline:none}
.acb{width:36px;height:36px;border-radius:50%;border:none;background:#fff;color:#000;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}.acb:disabled{opacity:.4}
.foot-copy{text-align:center;font-size:10.5px;color:var(--mu);margin-top:6px}.foot-copy a{color:#d4d4d8;text-decoration:underline;cursor:pointer}
.vo{position:fixed;inset:0;background:#000;z-index:90;display:none;flex-direction:column;justify-content:space-between;padding:24px 20px 36px;text-align:center}.vo.show{display:flex}
.vorb{width:165px;height:165px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 45px rgba(255,255,255,.25);display:flex;align-items:center;justify-content:center;margin:24px auto}.vorb.ls{animation:pu 1.4s infinite}.vorb.sp{animation:sp .6s infinite alternate}
@keyframes pu{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}@keyframes sp{0%{transform:scale(.95)}100%{transform:scale(1.12)}}
.vtr{font-size:18px;font-weight:600;max-width:460px;margin:0 auto;min-height:48px}.vct{display:flex;justify-content:center;gap:26px}
.vcb{width:56px;height:56px;border-radius:50%;border:1px solid var(--bd);background:var(--s2);color:#fff;font-size:20px;cursor:pointer}.vcb.pr{width:66px;height:66px;background:#fff;color:#000;border:none;font-size:24px}
.md{position:fixed;inset:0;background:rgba(0,0,0,.84);display:none;align-items:center;justify-content:center;z-index:70;padding:16px}.md.show{display:flex}
.mc{background:var(--s1);border:1px solid var(--bd);border-radius:18px;width:100%;max-width:450px;padding:20px;max-height:86dvh;overflow-y:auto}
.mh{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}.cx{background:none;border:none;color:var(--mu);font-size:20px;cursor:pointer}
.fl{margin-bottom:12px}.fl label{display:block;font-size:12px;color:var(--mu);margin-bottom:5px}.fl input,.fl select,.fl textarea{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--bd);background:#000;color:#fff;font-size:13px;outline:none}
.pb{width:100%;padding:11px;border-radius:10px;border:none;background:#fff;color:#000;font-weight:700;font-size:14px;cursor:pointer;margin-top:6px}
.pls{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}.plc{background:#000;border:1px solid var(--bd);border-radius:12px;padding:10px 6px;text-align:center;cursor:pointer}.plc.act{border-color:#fff;background:var(--s2)}
.mi{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 11px;background:#000;border:1px solid var(--bd);border-radius:9px;margin-bottom:8px;font-size:12.5px}
</style></head><body>
<header class="hdr"><div class="hl"><button class="mb" onclick="tdr()">☰</button><div class="br"><div class="bi">B</div><span class="bn">Bris AI</span></div></div>
<div class="hr"><button id="tBtn" class="tb" onclick="oSet()">Free</button><div class="up" onclick="oProf()"><div class="av" id="uAv">U</div><span id="uNm">Profile</span></div></div></header>
<div class="ov" id="ov" onclick="tdr()"></div>
<aside class="dr" id="dr"><div style="display:flex;justify-content:space-between;align-items:center"><b>Bris Workspace</b><button class="cx" onclick="tdr()">✕</button></div>
<button class="nc" id="uNc" onclick="nChat()">+ New Chat</button>
<div class="ni" id="uMm" onclick="oMem()">Memory Store</div>
<div class="ni" id="uPr" onclick="oProf()">Profile & Photo</div>
<div class="ni" id="uSt" onclick="oSet()">Settings & Plans</div>
<div class="ni" onclick="oLegal()">Terms, Privacy & Copyright</div>
<div class="ni" id="instBtn" style="display:none" onclick="installPWA()">Install Web App</div>
<div class="df"><div id="pBd">Project: General</div><div id="lBd">Language: English</div><div style="margin-top:6px">© 2026 Bris AI. All rights reserved.</div></div></aside>
<main class="cw" id="cw"><div class="ci" id="ci"><div class="wl" id="ws"><h1 id="uWt">What are we building today?</h1><p id="uWs">Upload documents or images, start a voice conversation, or export PDF, Word, and Excel files.</p>
<div class="ch"><div class="cp" onclick="uPr('Build an Excel-ready CRM table for a fleet business with formulas')"><b>Excel CRM Template</b><div style="font-size:11.5px;color:var(--mu)">Contacts, pipeline & formulas</div></div>
<div class="cp" onclick="uPr('Analyze the Electric Vehicle market opportunity for commercial fleets')"><b>EV Market Analysis</b><div style="font-size:11.5px;color:var(--mu)">TCO, charging & fleet strategy</div></div>
<div class="cp" onclick="uPr('Create a monthly cashflow and expense tracker table with formulas')"><b>Financial Tracker</b><div style="font-size:11.5px;color:var(--mu)">Exportable spreadsheet</div></div>
<div class="cp" onclick="uPr('Draft a crisp B2B partnership proposal email')"><b>B2B Outreach Draft</b><div style="font-size:11.5px;color:var(--mu)">High-converting pitch</div></div></div></div></div></main>
<div class="cmpw"><div class="cmp"><div class="pbar" id="pb"><img id="pi" src="" style="display:none"><span id="pn" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span><button class="cx" style="font-size:15px" onclick="cFl()">✕</button></div>
<div class="irow"><input type="file" id="fi" hidden accept="image/*,.pdf,.docx,.txt,.csv,.md"><button class="atb" onclick="document.getElementById('fi').click()">+</button>
<textarea id="inp" rows="1" placeholder="Ask Bris AI..." onkeydown="hk(event)" oninput="oic(this)"></textarea>
<button class="acb" id="sab" onclick="hsa()"><svg id="vic" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><line x1="4" y1="10" x2="4" y2="14"/><line x1="8" y1="6" x2="8" y2="18"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="16" y1="6" x2="16" y2="18"/><line x1="20" y1="10" x2="20" y2="14"/></svg>
<svg id="sic" style="display:none" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg></button></div></div>
<div class="foot-copy">© 2026 Bris AI. Verify critical outputs. <a onclick="oLegal()">Terms & Copyright</a></div></div>

<div class="vo" id="vo"><div style="display:flex;justify-content:space-between"><button class="cx" onclick="cVm()">←</button><b>Bris Voice</b><span id="vlt" style="font-size:12px;color:var(--mu)">English</span></div>
<div><div id="vst" style="color:var(--mu);font-size:14px">Go ahead, I'm listening...</div><div class="vorb ls" id="vorb"><svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"><line x1="4" y1="10" x2="4" y2="14"/><line x1="8" y1="6" x2="8" y2="18"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="16" y1="6" x2="16" y2="18"/><line x1="20" y1="10" x2="20" y2="14"/></svg></div><div class="vtr" id="vtr"></div></div>
<div class="vct"><button class="vcb pr" onclick="rVl()">🎙️</button><button class="vcb" onclick="cVm()">✕</button></div></div>

<div class="md" id="pMd"><div class="mc"><div class="mh"><h3>Profile & Workspace</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="fl"><label>Header Profile Photo (Optional)</label><input type="file" accept="image/*" onchange="hAv(event)"></div>
<div class="fl"><label>Full Name</label><input id="pNm" placeholder="e.g. Sserugo Blair"></div><div class="fl"><label>Email</label><input id="pEm" placeholder="name@company.com"></div>
<div class="fl"><label>Country</label><select id="pCo"></select></div><div class="fl"><label>Active Project</label><input id="pPr" placeholder="e.g. Blair Motors"></div>
<button class="pb" onclick="sProf()">Save Profile</button></div></div>

<div class="md" id="sMd"><div class="mc"><div class="mh"><h3>Settings & Subscriptions</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="pls"><div class="plc" id="pl-free" onclick="sPl('free')"><b>Free</b><div style="font-size:11px;color:#d4d4d8">$0/mo</div><div style="font-size:10px;color:var(--mu)">Core chat & export</div></div>
<div class="plc" id="pl-standard" onclick="sPl('standard')"><b>Standard</b><div style="font-size:11px;color:#d4d4d8">$12/mo</div><div style="font-size:10px;color:var(--mu)">Extended & memory</div></div>
<div class="plc" id="pl-pro" onclick="sPl('pro')"><b>Pro</b><div style="font-size:11px;color:#d4d4d8">$29/mo</div><div style="font-size:10px;color:var(--mu)">Max context & depth</div></div></div>
<div class="fl"><label>Typography / Letter Style</label><select id="sFn" onchange="aFn(this.value)"><option value="-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">Clean Sans</option><option value="Georgia,serif">Editorial Serif</option><option value="ui-monospace,Menlo,monospace">Technical Mono</option></select></div>
<div class="fl"><label>Language (UI, AI Replies & Voice)</label><select id="sLg"><option>English</option><option>Swahili</option><option>Luganda</option><option>French</option><option>Arabic</option><option>Spanish</option><option>German</option><option>Portuguese</option><option>Chinese</option><option>Hindi</option></select></div>
<button class="pb" onclick="sSet()">Save & Apply</button></div></div>

<div class="md" id="mMd"><div class="mc"><div class="mh"><h3>Memory Store</h3><button class="cx" onclick="cMd()">✕</button></div><div id="mLs"></div></div></div>

<div class="md" id="eMd"><div class="mc"><div class="mh"><h3>Edit Message</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="fl"><textarea id="eTx" rows="4" style="resize:vertical"></textarea></div>
<button class="pb" onclick="submitEdit()">Save & Regenerate</button></div></div>

<div class="md" id="lMd"><div class="mc"><div class="mh"><h3>Terms, Privacy & Copyright</h3><button class="cx" onclick="cMd()">✕</button></div>
<div style="font-size:12.5px;color:#d4d4d8;line-height:1.6">
<p style="margin-bottom:8px"><b>Copyright © 2026 Bris AI.</b> All software, interface design, and proprietary workflows are protected under applicable copyright laws.</p>
<p style="margin-bottom:8px"><b>Output Ownership & Parameters:</b> You retain rights to your inputs and exported documents. AI-generated outputs are provided for informational and drafting purposes; independently verify financial, legal, medical, and engineering figures.</p>
<p><b>Privacy & Data:</b> Session memory and profile preferences are stored strictly to personalize your workspace and may be deleted anytime from Memory Store.</p>
</div></div></div>

<script>
const CS=["Afghanistan","Albania","Algeria","Andorra","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan","Bahamas","Bahrain","Bangladesh","Barbados","Belarus","Belgium","Belize","Benin","Bhutan","Bolivia","Bosnia and Herzegovina","Botswana","Brazil","Brunei","Bulgaria","Burkina Faso","Burundi","Cambodia","Cameroon","Canada","Cape Verde","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Croatia","Cuba","Cyprus","Czech Republic","Denmark","Djibouti","Dominican Republic","DR Congo","Ecuador","Egypt","El Salvador","Equatorial Guinea","Eritrea","Estonia","Eswatini","Ethiopia","Fiji","Finland","France","Gabon","Gambia","Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guyana","Haiti","Honduras","Hungary","Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy","Ivory Coast","Jamaica","Japan","Jordan","Kazakhstan","Kenya","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho","Liberia","Libya","Lithuania","Luxembourg","Madagascar","Malawi","Malaysia","Maldives","Mali","Malta","Mauritania","Mauritius","Mexico","Moldova","Monaco","Mongolia","Montenegro","Morocco","Mozambique","Myanmar","Namibia","Nepal","Netherlands","New Zealand","Nicaragua","Niger","Nigeria","North Macedonia","Norway","Oman","Pakistan","Palestine","Panama","Papua New Guinea","Paraguay","Peru","Philippines","Poland","Portugal","Qatar","Romania","Russia","Rwanda","Saudi Arabia","Senegal","Serbia","Seychelles","Sierra Leone","Singapore","Slovakia","Slovenia","Somalia","South Africa","South Korea","South Sudan","Spain","Sri Lanka","Sudan","Suriname","Sweden","Switzerland","Syria","Taiwan","Tajikistan","Tanzania","Thailand","Togo","Trinidad and Tobago","Tunisia","Turkey","Turkmenistan","Uganda","Ukraine","United Arab Emirates","United Kingdom","United States","Uruguay","Uzbekistan","Venezuela","Vietnam","Yemen","Zambia","Zimbabwe"];
const UI={
  English:{w:"What are we building today?",s:"Upload documents or images, start a voice conversation, or export PDF, Word, and Excel files.",p:"Ask Bris AI...",n:"+ New Chat",m:"Memory Store",pr:"Profile & Photo",st:"Settings & Plans",c:"en-US"},
  Swahili:{w:"Tunajenga nini leo?",s:"Pakia hati au picha, anza mazungumzo ya sauti, au pakua faili za PDF, Word na Excel.",p:"Uliza Bris AI...",n:"+ Mazungumzo Mapya",m:"Kumbukumbu",pr:"Wasifu na Picha",st:"Mipangilio na Vifurushi",c:"sw-KE"},
  Luganda:{w:"Tukola ki leero?",s:"Teekako ebiwandiiko oba ebifaananyi, yogera mu ddoboozi, oba funa empapula.",p:"Buuza Bris AI...",n:"+ Emboozi Empya",m:"Ebikuumiddwa",pr:"Ebikukwatako",st:"Entegeka",c:"en-UG"},
  French:{w:"Que construisons-nous aujourd'hui ?",s:"Importez des documents ou images, parlez à l'IA ou exportez en PDF, Word et Excel.",p:"Demandez à Bris AI...",n:"+ Nouvelle discussion",m:"Mémoire",pr:"Profil et photo",st:"Paramètres et forfaits",c:"fr-FR"},
  Arabic:{w:"ماذا نبني اليوم؟",s:"ارفع المستندات أو الصور، أو ابدأ محادثة صوتية، أو صدّر ملفات PDF و Word.",p:"اسأل Bris AI...",n:"+ محادثة جديدة",m:"الذاكرة",pr:"الملف الشخصي",st:"الإعدادات والخطط",c:"ar-SA"},
  Spanish:{w:"¿Qué vamos a construir hoy?",s:"Sube documentos o imágenes, inicia voz o exporta archivos PDF, Word y Excel.",p:"Pregunta a Bris AI...",n:"+ Nuevo chat",m:"Memoria",pr:"Perfil y foto",st:"Ajustes y planes",c:"es-ES"},
  German:{w:"Was bauen wir heute?",s:"Lade Dokumente hoch, starte Sprachmodus oder exportiere PDF-, Word- und Excel-Dateien.",p:"Frage Bris AI...",n:"+ Neuer Chat",m:"Speicher",pr:"Profil & Foto",st:"Einstellungen & Pläne",c:"de-DE"},
  Portuguese:{w:"O que vamos construir hoje?",s:"Envie documentos, converse por voz ou exporte arquivos PDF, Word e Excel.",p:"Pergunte ao Bris AI...",n:"+ Novo chat",m:"Memória",pr:"Perfil e foto",st:"Configurações e planos",c:"pt-PT"},
  Chinese:{w:"今天我们要构建什么？",s:"上传文档或图片，开启语音对话，或导出 PDF、Word 和 Excel 文件。",p:"询问 Bris AI...",n:"+ 新对话",m:"记忆库",pr:"个人资料与头像",st:"设置与订阅",c:"zh-CN"},
  Hindi:{w:"आज हम क्या बना रहे हैं?",s:"दस्तावेज़ अपलोड करें, वॉयस शुरू करें, या PDF, Word और Excel निर्यात करें।",p:"Bris AI से पूछें...",n:"+ नई चैट",m:"मेमोरी स्टोर",pr:"प्रोफ़ाइल और फ़ोटो",st:"सेटिंग्स और प्लान",c:"hi-IN"}
};
const sid=localStorage.getItem("bris_sid")||("u_"+Math.random().toString(36).slice(2,11));localStorage.setItem("bris_sid",sid);
let tier=localStorage.getItem("bris_tier")||"free",lang=localStorage.getItem("bris_lang")||"English",att=null,busy=false,vOn=false,rec=null,msgIdx=0,editTarget=null,deferredPrompt=null;

window.addEventListener("beforeinstallprompt",e=>{e.preventDefault();deferredPrompt=e;document.getElementById("instBtn").style.display="block"});
function installPWA(){if(deferredPrompt){deferredPrompt.prompt();deferredPrompt=null}}

function init(){
  document.getElementById("pCo").innerHTML=`<option value="">Select Country...</option>`+CS.map(c=>`<option>${c}</option>`).join("");
  const sf=localStorage.getItem("bris_font");if(sf){aFn(sf);document.getElementById("sFn").value=sf}
  const sn=localStorage.getItem("bris_name"),sa=localStorage.getItem("bris_avatar"),sp=localStorage.getItem("bris_project");
  if(sn){document.getElementById("uNm").textContent=sn.split(" ")[0];document.getElementById("uAv").textContent=sn[0].toUpperCase()}
  if(sa)document.getElementById("uAv").innerHTML=`<img src="${sa}">`;
  if(sp)document.getElementById("pBd").textContent="Project: "+sp;
  aLg(lang);uTi();uSb();
}
function aFn(v){document.documentElement.style.setProperty("--fn",v);localStorage.setItem("bris_font",v)}
function aLg(l){lang=l;const t=UI[l]||UI.English;if(document.getElementById("uWt"))document.getElementById("uWt").textContent=t.w;if(document.getElementById("uWs"))document.getElementById("uWs").textContent=t.s;document.getElementById("inp").placeholder=t.p;document.getElementById("uNc").textContent=t.n;document.getElementById("uMm").textContent=t.m;document.getElementById("uPr").textContent=t.pr;document.getElementById("uSt").textContent=t.st;document.getElementById("lBd").textContent="Language: "+l;document.getElementById("vlt").textContent=l}
function uTi(){const b=document.getElementById("tBtn");b.textContent=tier;b.classList.toggle("pro",tier!=="free");document.querySelectorAll(".plc").forEach(e=>e.classList.remove("act"));const a=document.getElementById("pl-"+tier);if(a)a.classList.add("act")}
function sPl(p){tier=p;localStorage.setItem("bris_tier",p);uTi()}
function tdr(){document.getElementById("dr").classList.toggle("open");document.getElementById("ov").classList.toggle("show")}
function cMd(){document.querySelectorAll(".md").forEach(m=>m.classList.remove("show"))}
function oic(e){e.style.height="auto";e.style.height=Math.min(e.scrollHeight,130)+"px";uSb()}
function uSb(){const h=document.getElementById("inp").value.trim().length>0||Boolean(att);document.getElementById("vic").style.display=h?"none":"block";document.getElementById("sic").style.display=h?"block":"none"}
function hsa(){if(document.getElementById("inp").value.trim()||att)send();else oVm()}
function hk(e){if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();if(document.getElementById("inp").value.trim()||att)send()}}
function uPr(t){const i=document.getElementById("inp");i.value=t;oic(i);send()}
function esc(s){return s.replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]))}

/* Smart Multilingual Speech Engine (Handles devices missing specific language packs) */
function speakOut(text,onDone){
  if(!("speechSynthesis"in window)){if(onDone)onDone();return}
  window.speechSynthesis.cancel();
  const clean=text.replace(/[#*`|>_-]/g," ").replace(/\s+/g," ").trim();
  const u=new SpeechSynthesisUtterance(clean);
  const targetCode=(UI[lang]||UI.English).c;
  const voices=window.speechSynthesis.getVoices();
  const exact=voices.find(v=>v.lang.toLowerCase()===targetCode.toLowerCase());
  const prefix=voices.find(v=>v.lang.toLowerCase().startsWith(targetCode.slice(0,2).toLowerCase()));
  if(exact){u.voice=exact;u.lang=exact.lang}
  else if(prefix){u.voice=prefix;u.lang=prefix.lang}
  else{u.lang=targetCode}
  u.onend=()=>{if(onDone)onDone()};
  u.onerror=()=>{if(onDone)onDone()};
  window.speechSynthesis.speak(u);
}
if("speechSynthesis"in window)window.speechSynthesis.onvoiceschanged=()=>window.speechSynthesis.getVoices();

function md(t){
  let h=esc(t).replace(/```(\w*)\n([\s\(\S\)]*?)```/g,(_,l,c)=>`<pre><code>${c.trim()}</code></pre>`).replace(/`([^`]+)`/g,'<code>$1</code>');
  h=h.replace(/((?:\|.*\|\n?)+)/g,b=>{const ls=b.trim().split("\n").map(l=>l.trim()).filter(Boolean);if(ls.length<2||!ls[1].includes("---"))return b;const pr=r=>r.replace(/^\||\|$/g,"").split("|").map(c=>c.trim());return"<table><thead><tr>"+pr(ls[0]).map(x=>`<th>${x}</th>`).join("")+"</tr></thead><tbody>"+ls.slice(2).map(r=>"<tr>"+pr(r).map(c=>`<td>${c}</td>`).join("")+"</tr>").join("")+"</tbody></table>"});
  return`<p>${h.replace(/^### (.*)$/gm,'<h3>$1</h3>').replace(/^## (.*)$/gm,'<h2>$1</h2>').replace(/^# (.*)$/gm,'<h1>$1</h1>').replace(/\*\*(.*?)\*\*/g,'<b>$1</b>').replace(/^\s*[-*]\s+(.*)$/gm,'<li>$1</li>').replace(/(<li>.*<\/li>\n?)+/g,'<ul>$&</ul>').replace(/\n{2,}/g,'</p><p>').replace(/\n/g,'<br>')}</p>`;
}

document.getElementById("fi").addEventListener("change",e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{const im=f.type.startsWith("image/");att={name:f.name,b64:r.result.split(",")[1],im,url:im?r.result:null};document.getElementById("pn").textContent=f.name;const pi=document.getElementById("pi");if(im){pi.src=r.result;pi.style.display="block"}else pi.style.display="none";document.getElementById("pb").classList.add("show");uSb()};r.readAsDataURL(f)});
function cFl(){att=null;document.getElementById("fi").value="";document.getElementById("pb").classList.remove("show");uSb()}

function addU(t,f,idx){
  const w=document.getElementById("ws");if(w)w.remove();
  const d=document.createElement("div");d.className="msg user";d.dataset.idx=idx;d.dataset.raw=t;
  const mh=f?(f.im?`<img src="${f.url}">`:`<div style="font-size:11px;margin-bottom:4px;opacity:.8">${esc(f.name)}</div>`):"";
  d.innerHTML=`<div class="bb">${mh}<div class="utx">${esc(t)}</div></div><div class="ma"><button class="ab" onclick="openEdit(this)">Edit</button></div>`;
  document.getElementById("ci").appendChild(d);sb();return d;
}
function addA(idx){
  const d=document.createElement("div");d.className="msg ai";d.dataset.idx=idx;
  d.innerHTML=`<div class="bb"><span style="color:var(--mu)">Thinking...</span></div>`;
  document.getElementById("ci").appendChild(d);sb();return d;
}

function openEdit(btn){
  const msgEl=btn.closest(".msg");
  editTarget=msgEl;
  document.getElementById("eTx").value=msgEl.dataset.raw||"";
  document.getElementById("eMd").classList.add("show");
}
async function submitEdit(){
  const newTxt=document.getElementById("eTx").value.trim();
  if(!newTxt||!editTarget)return;
  const idx=parseInt(editTarget.dataset.idx||"0",10);
  editTarget.dataset.raw=newTxt;
  editTarget.querySelector(".utx").textContent=newTxt;
  let sib=editTarget.nextElementSibling;
  while(sib){const nxt=sib.nextElementSibling;sib.remove();sib=nxt}
  msgIdx=idx+1;
  cMd();
  await runStream(newTxt,null,idx);
}

function exportDoc(htmlContent,title,ext){
  const docHtml=`<html><head><meta charset="utf-8"><title>${title}</title><style>body{font-family:Arial,sans-serif;line-height:1.6;padding:30px;color:#111}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #999;padding:8px;text-align:left}th{background:#eee}</style></head><body>${htmlContent}<hr><p style="font-size:11px;color:#666">Generated by Bris AI • © 2026 Bris AI</p></body></html>`;
  if(ext==="pdf"){
    const w=window.open("","_blank");
    if(w){w.document.write(docHtml);w.document.close();w.focus();setTimeout(()=>w.print(),350)}
  }else{
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob(["\uFEFF"+docHtml],{type:"application/msword"}));
    a.download=`Bris_AI_${title}.doc`;a.click();
  }
}

function enh(d,raw,promptText,userIdx){
  const bb=d.querySelector(".bb");
  bb.querySelectorAll("table").forEach((tb,i)=>{if(tb.parentElement.classList.contains("tsc"))return;const bx=document.createElement("div");bx.className="tbx";const sc=document.createElement("div");sc.className="tsc";tb.parentNode.insertBefore(bx,tb);sc.appendChild(tb);bx.appendChild(sc);const br=document.createElement("div");br.className="tbar";br.innerHTML=`<span style="font-size:11px;color:var(--mu)">Excel Table</span>`;const bt=document.createElement("button");bt.className="dl";bt.textContent="Export .csv";bt.onclick=()=>{const rows=Array.from(tb.querySelectorAll("tr")).map(tr=>Array.from(tr.querySelectorAll("th,td")).map(td=>`"${td.innerText.replace(/"/g,'""')}"`).join(",")).join("\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\uFEFF"+rows],{type:"text/csv"}));a.download=`bris_${i+1}.csv`;a.click()};br.appendChild(bt);bx.appendChild(br)});
  const ac=document.createElement("div");ac.className="ma";
  const sp=document.createElement("button");sp.className="ab";sp.textContent="Listen";
  sp.onclick=()=>{if(speechSynthesis.speaking){speechSynthesis.cancel();sp.textContent="Listen";return}sp.textContent="Stop";speakOut(raw,()=>sp.textContent="Listen")};
  const cp=document.createElement("button");cp.className="ab";cp.textContent="Copy";
  cp.onclick=()=>{navigator.clipboard.writeText(raw);cp.textContent="Copied";setTimeout(()=>cp.textContent="Copy",1500)};
  const pdfBtn=document.createElement("button");pdfBtn.className="ab";pdfBtn.textContent="PDF";
  pdfBtn.onclick=()=>exportDoc(bb.innerHTML,"Report","pdf");
  const docBtn=document.createElement("button");docBtn.className="ab";docBtn.textContent="Word";
  docBtn.onclick=()=>exportDoc(bb.innerHTML,"Document","doc");
  const rty=document.createElement("button");rty.className="ab";rty.textContent="Retry";
  rty.onclick=async()=>{d.remove();msgIdx=userIdx+1;await runStream(promptText,null,userIdx)};
  ac.append(sp,cp,pdfBtn,docBtn,rty);d.appendChild(ac);
}

function sb(){const w=document.getElementById("cw");w.scrollTop=w.scrollHeight}

async function runStream(q,cf,truncateAt=-1){
  busy=true;document.getElementById("sab").disabled=true;
  const uIdx=truncateAt>=0?truncateAt:msgIdx-1;
  const ad=addA(msgIdx++),ab=ad.querySelector(".bb");let raw="";
  try{
    const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,q,tier,lang,truncate_at:truncateAt,file_b64:cf?cf.b64:"",filename:cf?cf.name:""})});
    const rd=res.body.getReader(),dc=new TextDecoder();
    while(true){const{value,done}=await rd.read();if(done)break;for(const l of dc.decode(value,{stream:true}).split("\n")){if(!l.startsWith("data:"))continue;const p=l.slice(5).trim();if(p==="[DONE]")continue;try{const j=JSON.parse(p);if(j.t){raw+=j.t;ab.innerHTML=md(raw);sb()}}catch(e){}}}
    enh(ad,raw,q,uIdx);
  }catch(e){ab.innerHTML=`<span style="color:#f87171">Connection error. Try again.</span>`}
  finally{busy=false;document.getElementById("sab").disabled=false;uSb();sb()}
}

async function send(){
  if(busy)return;const inp=document.getElementById("inp"),q=inp.value.trim();if(!q&&!att)return;
  const cf=att;addU(q||"Analyze file",cf,msgIdx++);inp.value="";inp.style.height="auto";cFl();
  await runStream(q||"Analyze attachment",cf,-1);
}

function oVm(){const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR){alert("Use Chrome, Edge, or Safari for Voice Mode.");return}vOn=true;document.getElementById("vo").classList.add("show");rVl()}
function cVm(){vOn=false;if(rec){try{rec.stop()}catch(e){}rec=null}speechSynthesis.cancel();document.getElementById("vo").classList.remove("show")}
function rVl(){
  if(!vOn)return;speechSynthesis.cancel();const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(rec){try{rec.stop()}catch(e){}}
  const orb=document.getElementById("vorb"),st=document.getElementById("vst"),tr=document.getElementById("vtr");orb.className="vorb ls";st.textContent="Go ahead, I'm listening...";tr.textContent="";
  rec=new SR();rec.lang=(UI[lang]||UI.English).c;rec.interimResults=true;let fin="";
  rec.onresult=e=>{let it="";for(let i=e.resultIndex;i<e.results.length;i++){if(e.results[i].isFinal)fin+=e.results[i][0].transcript;else it+=e.results[i][0].transcript}tr.textContent=fin||it};
  rec.onend=async()=>{if(!vOn)return;const sp=(fin||tr.textContent).trim();if(!sp){st.textContent="Tap mic to speak";orb.className="vorb";return}
    orb.className="vorb";st.textContent="Thinking...";const uIdx=msgIdx;addU(sp,null,msgIdx++);const ad=addA(msgIdx++),ab=ad.querySelector(".bb");let raw="";
    const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,q:sp,tier,lang,voice_mode:true})});
    const rd=res.body.getReader(),dc=new TextDecoder();
    while(true){const{value,done}=await rd.read();if(done)break;for(const l of dc.decode(value,{stream:true}).split("\n")){if(!l.startsWith("data:"))continue;const p=l.slice(5).trim();if(p==="[DONE]")continue;try{const j=JSON.parse(p);if(j.t){raw+=j.t;ab.innerHTML=md(raw)}}catch(e){}}}
    enh(ad,raw,sp,uIdx);if(vOn){st.textContent="Speaking...";orb.className="vorb sp";tr.textContent=raw;speakOut(raw,()=>{if(vOn)rVl()})}
  };rec.start();
}

async function nChat(){await fetch("/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid})});location.reload()}
function hAv(e){const f=e.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{localStorage.setItem("bris_avatar",r.result);document.getElementById("uAv").innerHTML=`<img src="${r.result}">`};r.readAsDataURL(f)}
function oProf(){if(document.getElementById("dr").classList.contains("open"))tdr();document.getElementById("pNm").value=localStorage.getItem("bris_name")||"";document.getElementById("pEm").value=localStorage.getItem("bris_email")||"";document.getElementById("pCo").value=localStorage.getItem("bris_country")||"";document.getElementById("pPr").value=localStorage.getItem("bris_project")||"";document.getElementById("pMd").classList.add("show")}
async function sProf(){const name=document.getElementById("pNm").value.trim(),email=document.getElementById("pEm").value.trim(),country=document.getElementById("pCo").value.trim(),project=document.getElementById("pPr").value.trim();localStorage.setItem("bris_name",name);localStorage.setItem("bris_email",email);localStorage.setItem("bris_country",country);localStorage.setItem("bris_project",project);await fetch("/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,name,email,country,project,tier,lang})});init();cMd()}
function oSet(){if(document.getElementById("dr").classList.contains("open"))tdr();document.getElementById("sLg").value=lang;uTi();document.getElementById("sMd").classList.add("show")}
async function sSet(){const l=document.getElementById("sLg").value;localStorage.setItem("bris_lang",l);aLg(l);await fetch("/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,lang:l,tier})});uTi();cMd()}
function oLegal(){if(document.getElementById("dr").classList.contains("open"))tdr();document.getElementById("lMd").classList.add("show")}
async function oMem(){if(document.getElementById("dr").classList.contains("open"))tdr();const res=await fetch("/memory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid})});const d=await res.json(),ls=document.getElementById("mLs");ls.innerHTML="";const all=[...d.shared.map(x=>({...x,pool:"shared"})),...d.project.map(x=>({...x,pool:"proj:"+d.project_name}))];if(!all.length)ls.innerHTML=`<div style="color:var(--mu);font-size:13px">No memories saved yet.</div>`;else all.forEach(it=>{const r=document.createElement("div");r.className="mi";r.innerHTML=`<span>${esc(it.fact)}</span><button style="background:none;border:none;color:#f87171;cursor:pointer" onclick="dMem('${it.pool}','${esc(it.fact)}')">Delete</button>`;ls.appendChild(r)});document.getElementById("mMd").classList.add("show")}
async function dMem(pool,fact){await fetch("/mem-edit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sid,pool,fact})});oMem()}
init();
</script></body></html>
"""
