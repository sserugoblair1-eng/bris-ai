import os, json, base64, datetime, uuid
from io import BytesIO
from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis

client = Groq(api_key=os.environ["GROQ_API_KEY"])
db = Redis(url=os.environ["UPSTASH_REDIS_REST_URL"], token=os.environ["UPSTASH_REDIS_REST_TOKEN"])

PRIMARY = "openai/gpt-oss-120b"
VISION = "qwen/qwen3.8-27b"
FAST = "openai/gpt-oss-20b"
TODAY = datetime.date.today().strftime("%B %d, %Y")

try:
    LIVE = {m.id for m in client.models.list().data}
except Exception:
    LIVE = set()

def fast_model():
    return FAST if (not LIVE or FAST in LIVE) else next(iter(LIVE), PRIMARY)

def search(q, n=4):
    try:
        r = DDGS().text(q, max_results=n, timeout=6)
        return "\n".join(f"{i}. {x.get('title','')} - {x.get('body','')[:220]}" for i, x in enumerate(r or [], 1))
    except Exception:
        return ""

def read_file(fn, raw):
    n = fn.lower()
    try:
        if n.endswith(".pdf"):
            from pypdf import PdfReader
            return "\n".join(f"P{i+1}: {p.extract_text() or ''}" for i, p in enumerate(PdfReader(BytesIO(raw)).pages[:20]))[:12000]
        if n.endswith(".docx"):
            from docx import Document
            return "\n".join(p.text for p in Document(BytesIO(raw)).paragraphs[:120] if p.text.strip())[:10000]
        if n.endswith((".txt", ".csv", ".md", ".json")):
            return raw.decode("utf-8", errors="ignore")[:10000]
        return f"[File: {fn}]"
    except Exception:
        return ""

def get_u(uid):
    d = db.get(f"user:{uid}")
    u = json.loads(d) if d else {"name": "", "email": "", "country": "", "lang": "English", "project": "General", "tier": "free", "active_chat": ""}
    u["uid"] = uid
    return u

def save_u(uid, u):
    db.set(f"user:{uid}", json.dumps(u))

def get_idx(uid):
    d = db.get(f"chats:{uid}")
    return json.loads(d) if d else []

def save_idx(uid, idx):
    db.set(f"chats:{uid}", json.dumps(idx[:40]))

def get_th(uid, cid):
    if not cid:
        return {"id": "", "title": "New Chat", "project": "General", "messages": []}
    d = db.get(f"thread:{uid}:{cid}")
    return json.loads(d) if d else {"id": cid, "title": "New Chat", "project": "General", "messages": []}

def save_th(uid, th):
    cid = th["id"]
    th["messages"] = th["messages"][-60:]
    db.set(f"thread:{uid}:{cid}", json.dumps(th))
    idx = [c for c in get_idx(uid) if c["id"] != cid]
    idx.insert(0, {"id": cid, "title": th.get("title") or "New Chat", "project": th.get("project") or "General"})
    save_idx(uid, idx)

def get_mem(uid, pool="shared"):
    d = db.get(f"mem:{uid}:{pool}")
    return json.loads(d) if d else []

def save_mem(uid, pool, entries):
    db.set(f"mem:{uid}:{pool}", json.dumps(entries[:50]))

def post_process(uid, cid, q, reply):
    try:
        th = get_th(uid, cid)
        if th.get("title") in ("", "New Chat") and len(th.get("messages", [])) >= 2:
            tr = client.chat.completions.create(
                model=fast_model(), max_tokens=18, temperature=0.3,
                messages=[{"role": "system", "content": "Give a 2-5 word topic title for this chat. Output ONLY the title without quotes."},
                          {"role": "user", "content": f"U: {q[:200]}\nA: {reply[:200]}"}]
            )
            t = tr.choices[0].message.content.strip().strip('"\'.')[:40]
            if t:
                th["title"] = t
                save_th(uid, th)
    except Exception:
        pass
    try:
        r = client.chat.completions.create(
            model=fast_model(), max_tokens=200, temperature=0,
            messages=[{"role": "system", "content": f'Date: {TODAY}. Extract 0-2 durable facts about the user/business as JSON [{{"fact":"...","cat":"role|preference|project|location|other"}}]. Never store IDs/passwords/politics/religion. Return [] if none.'},
                      {"role": "user", "content": f"U: {q[:400]}\nA: {reply[:400]}"}]
        )
        raw = r.choices[0].message.content.strip()
        a, b = raw.find("["), raw.rfind("]")
        if a != -1 and b != -1:
            facts = json.loads(raw[a:b+1])
            proj = get_u(uid).get("project") or "General"
            pool = f"proj:{proj}" if proj != "General" else "shared"
            cur = get_mem(uid, pool)
            for f in facts:
                ft = str(f.get("fact", "")).strip()
                if ft and f.get("cat") not in {"government_id", "passport", "ssn", "politics", "religion"}:
                    if not any(ft.lower() in e["fact"].lower() for e in cur):
                        cur.append({"fact": ft, "cat": f.get("cat", "other"), "ts": TODAY})
            save_mem(uid, pool, cur)
    except Exception:
        pass

def sys_prompt(u, req_lang="", voice=False):
    uid, proj = u["uid"], u.get("project") or "General"
    mem = (get_mem(uid, f"proj:{proj}") if proj != "General" else []) + get_mem(uid, "shared")
    mtxt = "\n".join(f"- {e['fact']}" for e in mem[:12])
    lang = req_lang or u.get("lang") or "English"
    vr = "VOICE MODE: Reply in 2-4 natural spoken sentences with NO markdown or tables." if voice else "Use clean Markdown. Never tell users to copy-paste into Word/Notepad and never output fake data: links; the UI provides PDF, Word, and CSV export buttons."
    return f"Date: {TODAY}. You are Bris AI, a crisp, high-precision assistant.\nUser: {u.get('name') or 'User'} | Country: {u.get('country') or 'Unknown'} | Language: {lang} | Plan: {(u.get('tier') or 'free').upper()} | Project: {proj}\nLong-Term Memory:\n{mtxt or '(none)'}\nRULES:\n1. MANDATORY: Reply strictly in {lang}.\n2. Match user energy. Short greeting = one short sentence. Never say 'As an AI'.\n3. {vr}\n4. Localize currency and laws to {u.get('country') or 'user context'}."

def stream_ai(uid, cid, q, tier, fc="", img="", req_lang="", voice=False, trunc=-1, bg=None):
    u = get_u(uid)
    u["tier"] = tier
    if req_lang:
        u["lang"] = req_lang
    if not cid:
        cid = "c_" + uuid.uuid4().hex[:8]
    u["active_chat"] = cid
    save_u(uid, u)

    th = get_th(uid, cid)
    th["id"], th["project"] = cid, u.get("project") or "General"
    if isinstance(trunc, int) and trunc >= 0:
        th["messages"] = th["messages"][:trunc]
    th["messages"].append({"role": "user", "content": f"[Attachment] {q}".strip() if (img or fc) else q})
    save_th(uid, th)

    ctx = f"Document:\n{fc[:7000]}\n\n" if fc else ""
    cq = q.lower().strip().rstrip("?.!")
    if not img and not fc and len(cq.split()) > 4 and cq not in {"what do you see", "do it", "cool", "ok", "okay", "continue"}:
        sr = search(q)
        if sr:
            ctx += f"Web:\n{sr}\n\n"

    msgs = [{"role": "system", "content": sys_prompt(u, req_lang, voice)}] + [{"role": m["role"], "content": m["content"]} for m in th["messages"][-13:-1]]
    if img:
        msgs.append({"role": "user", "content": [{"type": "text", "text": ctx + (q or "Analyze image.")}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}}]})
    else:
        msgs.append({"role": "user", "content": (ctx + q) if ctx else q})

    mt = 8192 if tier == "pro" else (5120 if tier == "standard" else 3072)
    cands = [VISION] if img else ([PRIMARY] + FALLBACK)
    if LIVE:
        cands = [m for m in cands if m in LIVE] or list(LIVE)[:3]

    full, err = "", "No models available"
    for m in cands:
        try:
            st = client.chat.completions.create(model=m, max_tokens=mt, temperature=0.5, messages=msgs, stream=True)
            for ch in st:
                d = ch.choices[0].delta.content if ch.choices else None
                if d:
                    full += d
                    yield f"data:{json.dumps({'t': d, 'cid': cid})}\n\n"
            if full:
                break
        except Exception as e:
            err, full = str(e), ""
            continue

    if not full:
        full = f"Error: {err}"
        yield f"data:{json.dumps({'t': full, 'cid': cid})}\n\n"

    th["messages"].append({"role": "assistant", "content": full})
    save_th(uid, th)
    if bg:
        bg.add_task(post_process, uid, cid, q, full)
    else:
        post_process(uid, cid, q, full)
    yield f"data:{json.dumps({'done': True, 'cid': cid})}\n\n"

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "models": list(LIVE)}

@app.get("/manifest.json")
def manifest():
    return JSONResponse({"name": "Bris AI", "short_name": "Bris AI", "start_url": "/", "display": "standalone", "background_color": "#000000", "theme_color": "#000000"})

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML

@app.post("/init")
async def init_ws(r: Request):
    b = await r.json()
    uid = b.get("uid", "default")
    u, chats = get_u(uid), get_idx(uid)
    cid = b.get("cid") or u.get("active_chat") or (chats[0]["id"] if chats else "")
    return {"user": u, "chats": chats, "thread": get_th(uid, cid)}

@app.post("/new-chat")
async def new_chat(r: Request):
    b = await r.json()
    uid = b.get("uid", "default")
    u, cid = get_u(uid), "c_" + uuid.uuid4().hex[:8]
    u["active_chat"] = cid
    save_u(uid, u)
    th = {"id": cid, "title": "New Chat", "project": u.get("project") or "General", "messages": []}
    save_th(uid, th)
    return {"thread": th, "chats": get_idx(uid)}

@app.post("/switch-chat")
async def switch_chat(r: Request):
    b = await r.json()
    uid, cid = b.get("uid", "default"), b.get("cid", "")
    u = get_u(uid)
    u["active_chat"] = cid
    save_u(uid, u)
    return {"thread": get_th(uid, cid)}

@app.post("/chat-action")
async def chat_act(r: Request):
    b = await r.json()
    uid, cid, act = b.get("uid", "default"), b.get("cid", ""), b.get("action", "")
    idx = get_idx(uid)
    if act == "delete":
        db.delete(f"thread:{uid}:{cid}")
        idx = [c for c in idx if c["id"] != cid]
        save_idx(uid, idx)
    elif act == "rename" and b.get("title"):
        th = get_th(uid, cid)
        th["title"] = b["title"].strip()[:50]
        save_th(uid, th)
    return {"chats": get_idx(uid)}

@app.post("/ask")
async def ask(r: Request, bg: BackgroundTasks):
    b = await r.json()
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
    return StreamingResponse(stream_ai(b.get("uid", "default"), b.get("cid", ""), b.get("q", ""), b.get("tier", "free"), fc, img, b.get("lang", ""), bool(b.get("voice_mode", False)), b.get("trunc", -1), bg), media_type="text/event-stream")

@app.post("/profile")
async def prof(r: Request):
    b = await r.json()
    uid = b.get("uid", "default")
    u = get_u(uid)
    for k in ["name", "email", "country", "lang", "project", "tier"]:
        if k in b and b[k] is not None:
            u[k] = str(b[k]).strip() or ("General" if k == "project" else "")
    save_u(uid, u)
    return {"ok": True}

@app.post("/memory")
async def mem(r: Request):
    b = await r.json()
    uid = b.get("uid", "default")
    proj = get_u(uid).get("project") or "General"
    return {"shared": get_mem(uid, "shared"), "project": get_mem(uid, f"proj:{proj}") if proj != "General" else [], "project_name": proj}

@app.post("/mem-edit")
async def mem_ed(r: Request):
    b = await r.json()
    uid, pool, act = b.get("uid", "default"), b.get("pool", "shared"), b.get("action", "delete")
    cur = get_mem(uid, pool)
    if act == "delete":
        cur = [e for e in cur if e["fact"] != b.get("fact")]
    elif act == "add" and b.get("fact"):
        cur.append({"fact": b["fact"].strip(), "cat": "manual", "ts": TODAY})
    elif act == "edit" and b.get("new"):
        for e in cur:
            if e["fact"] == b.get("old"):
                e["fact"] = b["new"].strip()
    save_mem(uid, pool, cur)
    return {"ok": True}

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"><meta name="theme-color" content="#000"><link rel="manifest" href="/manifest.json"><title>Bris AI</title>
<style>
:root{--bg:#000;--s1:#0c0c0c;--s2:#171717;--bd:#262626;--tx:#fff;--mu:#8e8e93;--fn:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
*{margin:0;padding:0;box-sizing:border-box}html,body{height:100dvh;overflow:hidden;font-family:var(--fn);background:var(--bg);color:var(--tx)}body{display:flex;flex-direction:column}
.hdr{height:56px;border-bottom:1px solid var(--bd);padding:0 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0}
.flx{display:flex;align-items:center;gap:9px}.mb{background:none;border:none;color:#fff;font-size:20px;cursor:pointer;padding:6px}
.bi{width:30px;height:30px;background:#fff;color:#000;border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:800}
.tb{padding:4px 11px;border-radius:99px;font-size:11px;font-weight:600;border:1px solid var(--bd);background:var(--s1);color:#fff;cursor:pointer;text-transform:capitalize}.tb.pro{background:#fff;color:#000}
.up{display:flex;align-items:center;gap:7px;padding:4px 11px 4px 5px;border-radius:99px;border:1px solid var(--bd);background:var(--s1);cursor:pointer;font-size:12px}
.av{width:23px;height:23px;border-radius:50%;background:#fff;color:#000;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;overflow:hidden}.av img{width:100%;height:100%;object-fit:cover}
.ov{position:fixed;inset:0;background:rgba(0,0,0,.82);display:none;z-index:40}.ov.show{display:block}
.dr{position:fixed;top:0;left:-300px;width:290px;height:100dvh;background:var(--s1);border-right:1px solid var(--bd);transition:left .25s;z-index:50;display:flex;flex-direction:column;padding:16px 14px}.dr.open{left:0}
.nc{width:100%;padding:11px;border-radius:11px;background:#fff;border:none;color:#000;font-weight:700;font-size:13px;cursor:pointer;margin:12px 0}
.ni{padding:9px 11px;border-radius:9px;cursor:pointer;font-size:13px}.ni:hover{background:var(--s2)}
.sl{font-size:10.5px;font-weight:700;color:var(--mu);text-transform:uppercase;letter-spacing:.7px;margin:10px 8px 4px}
.cl{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:3px}
.ci-row{display:flex;align-items:center;justify-content:space-between;padding:8px 10px;border-radius:9px;cursor:pointer;font-size:12.5px;color:#d4d4d8;gap:6px}.ci-row:hover,.ci-row.act{background:var(--s2);color:#fff}
.ct{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ca button{background:none;border:none;color:var(--mu);font-size:12px;cursor:pointer;padding:2px 4px}.ca button:hover{color:#fff}
.pbx{padding:8px 10px;border-radius:9px;background:#000;border:1px solid var(--bd);cursor:pointer;display:flex;justify-content:space-between;font-size:12px}.pbx:hover{border-color:#fff}
.pinp{width:100%;background:#000;border:1px solid #fff;color:#fff;padding:6px 8px;border-radius:7px;font-size:12px;outline:none}
.df{padding-top:10px;border-top:1px solid var(--bd);font-size:11px;color:var(--mu);margin-top:8px}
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
.cmpw{padding:8px 16px 10px;border-top:1px solid var(--bd)}.cmp{max-width:760px;margin:0 auto;background:var(--s1);border:1px solid var(--bd);border-radius:22px;padding:7px 9px;display:flex;flex-direction:column;gap:6px}
.pbar{display:none;align-items:center;gap:8px;padding:5px 8px;background:var(--s2);border-radius:10px;font-size:12px}.pbar.show{display:flex}.pbar img{width:32px;height:32px;border-radius:6px;object-fit:cover}
.irow{display:flex;align-items:flex-end;gap:8px}.atb{width:36px;height:36px;border-radius:50%;border:1px solid var(--bd);background:var(--s2);color:#fff;font-size:19px;cursor:pointer;flex-shrink:0}
textarea{flex:1;background:transparent;border:none;color:#fff;font-family:inherit;font-size:14.5px;line-height:1.45;resize:none;max-height:130px;padding:7px 4px;outline:none}
.acb{width:36px;height:36px;border-radius:50%;border:none;background:#fff;color:#000;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}.acb:disabled{opacity:.4}
.fc{text-align:center;font-size:10.5px;color:var(--mu);margin-top:6px}.fc a{color:#d4d4d8;text-decoration:underline;cursor:pointer}
.vo{position:fixed;inset:0;background:#000;z-index:90;display:none;flex-direction:column;justify-content:space-between;padding:24px 20px 36px;text-align:center}.vo.show{display:flex}
.vorb{width:160px;height:160px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 40px rgba(255,255,255,.25);display:flex;align-items:center;justify-content:center;margin:24px auto}.vorb.ls{animation:pu 1.4s infinite}.vorb.sp{animation:sp .6s infinite alternate}
@keyframes pu{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}@keyframes sp{0%{transform:scale(.95)}100%{transform:scale(1.12)}}
.vtr{font-size:18px;font-weight:600;max-width:460px;margin:0 auto;min-height:48px}.vct{display:flex;justify-content:center;gap:26px}
.vcb{width:56px;height:56px;border-radius:50%;border:1px solid var(--bd);background:var(--s2);color:#fff;font-size:20px;cursor:pointer}.vcb.pr{width:66px;height:66px;background:#fff;color:#000;border:none;font-size:24px}
.md{position:fixed;inset:0;background:rgba(0,0,0,.84);display:none;align-items:center;justify-content:center;z-index:70;padding:16px}.md.show{display:flex}
.mc{background:var(--s1);border:1px solid var(--bd);border-radius:18px;width:100%;max-width:460px;padding:20px;max-height:86dvh;overflow-y:auto}
.mh{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}.cx{background:none;border:none;color:var(--mu);font-size:20px;cursor:pointer}
.fl{margin-bottom:12px}.fl label{display:block;font-size:12px;color:var(--mu);margin-bottom:5px}.fl input,.fl select,.fl textarea{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--bd);background:#000;color:#fff;font-size:13px;outline:none}
.pb{width:100%;padding:11px;border-radius:10px;border:none;background:#fff;color:#000;font-weight:700;font-size:14px;cursor:pointer;margin-top:6px}
.pls{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}.plc{background:#000;border:1px solid var(--bd);border-radius:12px;padding:10px 6px;text-align:center;cursor:pointer}.plc.act{border-color:#fff;background:var(--s2)}
.mi{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:9px 11px;background:#000;border:1px solid var(--bd);border-radius:9px;margin-bottom:8px;font-size:12.5px}
.amr{display:flex;gap:6px;margin-bottom:12px}.amr input{flex:1;padding:9px 11px;border-radius:9px;border:1px solid var(--bd);background:#000;color:#fff;font-size:12.5px;outline:none}.amr button{padding:0 14px;border-radius:9px;border:none;background:#fff;color:#000;font-weight:700;font-size:12px;cursor:pointer}
</style></head><body>
<header class="hdr"><div class="flx"><button class="mb" onclick="tdr()">☰</button><div class="flx"><div class="bi">B</div><b>Bris AI</b></div></div>
<div class="flx"><button id="tBtn" class="tb" onclick="oSet()">Free</button><div class="up" onclick="oProf()"><div class="av" id="uAv">U</div><span id="uNm">Profile</span></div></div></header>
<div class="ov" id="ov" onclick="tdr()"></div>
<aside class="dr" id="dr"><div style="display:flex;justify-content:space-between;align-items:center"><b>Bris Workspace</b><button class="cx" onclick="tdr()">✕</button></div>
<button class="nc" id="uNc" onclick="nChat()">+ New Chat</button>
<div class="ni" id="uMm" onclick="oMem()">Memory Store</div><div class="ni" id="uPr" onclick="oProf()">Profile & Photo</div><div class="ni" id="uSt" onclick="oSet()">Settings & Plans</div><div class="ni" onclick="oLeg()">Terms & Copyright</div>
<div class="sl">Active Project (Tap to edit)</div><div id="pBox"><div class="pbx" onclick="edProj()"><span id="pBd">General</span><span style="color:var(--mu);font-size:11px">Edit</span></div></div>
<div class="sl">Saved Chats</div><div class="cl" id="cLs"></div>
<div class="df"><div id="lBd">Language: English</div><div>© 2026 Bris AI</div></div></aside>
<main class="cw" id="cw"><div class="ci" id="ci"></div></main>
<div class="cmpw"><div class="cmp"><div class="pbar" id="pb"><img id="pi" src="" style="display:none"><span id="pn" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span><button class="cx" style="font-size:15px" onclick="cFl()">✕</button></div>
<div class="irow"><input type="file" id="fi" hidden accept="image/*,.pdf,.docx,.txt,.csv,.md"><button class="atb" onclick="document.getElementById('fi').click()">+</button>
<textarea id="inp" rows="1" placeholder="Ask Bris AI..." onkeydown="hk(event)" oninput="oic(this)"></textarea>
<button class="acb" id="sab" onclick="hsa()"><svg id="vic" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><line x1="4" y1="10" x2="4" y2="14"/><line x1="8" y1="6" x2="8" y2="18"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="16" y1="6" x2="16" y2="18"/><line x1="20" y1="10" x2="20" y2="14"/></svg><svg id="sic" style="display:none" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg></button></div></div>
<div class="fc">© 2026 Bris AI. <a onclick="oLeg()">Terms & Copyright</a></div></div>
<div class="vo" id="vo"><div style="display:flex;justify-content:space-between"><button class="cx" onclick="cVm()">←</button><b>Bris Voice</b><span id="vlt" style="font-size:12px;color:var(--mu)">English</span></div>
<div><div id="vst" style="color:var(--mu);font-size:14px">Go ahead, I'm listening...</div><div class="vorb ls" id="vorb"><svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"><line x1="4" y1="10" x2="4" y2="14"/><line x1="8" y1="6" x2="8" y2="18"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="16" y1="6" x2="16" y2="18"/><line x1="20" y1="10" x2="20" y2="14"/></svg></div><div class="vtr" id="vtr"></div></div>
<div class="vct"><button class="vcb pr" onclick="rVl()">🎙️</button><button class="vcb" onclick="cVm()">✕</button></div></div>
<div class="md" id="pMd"><div class="mc"><div class="mh"><h3>Profile & Workspace</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="fl"><label>Header Profile Photo (Optional)</label><input type="file" accept="image/*" onchange="hAv(event)"></div>
<div class="fl"><label>Full Name</label><input id="pNm" placeholder="e.g. Sserugo Blair"></div><div class="fl"><label>Email</label><input id="pEm" placeholder="name@company.com"></div>
<div class="fl"><label>Country</label><select id="pCo"></select></div><div class="fl"><label>Active Project</label><input id="pPr" placeholder="e.g. Blair Motors"></div>
<button class="pb" onclick="sProf()">Save Profile</button></div></div>
<div class="md" id="sMd"><div class="mc"><div class="mh"><h3>Settings & Subscriptions</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="pls"><div class="plc" id="pl-free" onclick="sPl('free')"><b>Free</b><div style="font-size:11px;color:#d4d4d8">$0/mo</div></div><div class="plc" id="pl-standard" onclick="sPl('standard')"><b>Standard</b><div style="font-size:11px;color:#d4d4d8">$12/mo</div></div><div class="plc" id="pl-pro" onclick="sPl('pro')"><b>Pro</b><div style="font-size:11px;color:#d4d4d8">$29/mo</div></div></div>
<div class="fl"><label>Typography</label><select id="sFn" onchange="aFn(this.value)"><option value="-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">Clean Sans</option><option value="Georgia,serif">Editorial Serif</option><option value="ui-monospace,Menlo,monospace">Technical Mono</option></select></div>
<div class="fl"><label>Language (UI, AI & Voice)</label><select id="sLg"><option>English</option><option>Swahili</option><option>Luganda</option><option>French</option><option>Arabic</option><option>Spanish</option><option>German</option><option>Portuguese</option><option>Chinese</option><option>Hindi</option></select></div>
<button class="pb" onclick="sSet()">Save & Apply</button></div></div>
<div class="md" id="mMd"><div class="mc"><div class="mh"><h3>Long-Term Memory Store</h3><button class="cx" onclick="cMd()">✕</button></div>
<div class="amr"><input id="nmInp" placeholder="Add a fact to remember..."><button onclick="addMem()">+ Add</button></div><div id="mLs"></div></div></div>
<div class="md" id="eMd"><div class="mc"><div class="mh"><h3>Edit Message</h3><button class="cx" onclick="cMd()">✕</button></div><div class="fl"><textarea id="eTx" rows="4"></textarea></div><button class="pb" onclick="subEd()">Save & Regenerate</button></div></div>
<div class="md" id="lMd"><div class="mc"><div class="mh"><h3>Terms, Privacy & Copyright</h3><button class="cx" onclick="cMd()">✕</button></div><div style="font-size:12.5px;color:#d4d4d8;line-height:1.6"><p style="margin-bottom:8px"><b>Copyright © 2026 Bris AI.</b> All rights reserved.</p><p>You own your inputs and exported files. Verify critical outputs independently. Long-term memory and chats may be deleted anytime.</p></div></div></div>
<script>
const CS=["Afghanistan","Albania","Algeria","Andorra","Angola","Argentina","Armenia","Australia","Austria","Azerbaijan","Bahamas","Bahrain","Bangladesh","Barbados","Belarus","Belgium","Belize","Benin","Bhutan","Bolivia","Bosnia and Herzegovina","Botswana","Brazil","Brunei","Bulgaria","Burkina Faso","Burundi","Cambodia","Cameroon","Canada","Cape Verde","Central African Republic","Chad","Chile","China","Colombia","Comoros","Congo","Costa Rica","Croatia","Cuba","Cyprus","Czech Republic","Denmark","Djibouti","Dominican Republic","DR Congo","Ecuador","Egypt","El Salvador","Equatorial Guinea","Eritrea","Estonia","Eswatini","Ethiopia","Fiji","Finland","France","Gabon","Gambia","Georgia","Germany","Ghana","Greece","Guatemala","Guinea","Guyana","Haiti","Honduras","Hungary","Iceland","India","Indonesia","Iran","Iraq","Ireland","Israel","Italy","Ivory Coast","Jamaica","Japan","Jordan","Kazakhstan","Kenya","Kuwait","Kyrgyzstan","Laos","Latvia","Lebanon","Lesotho","Liberia","Libya","Lithuania","Luxembourg","Madagascar","Malawi","Malaysia","Maldives","Mali","Malta","Mauritania","Mauritius","Mexico","Moldova","Monaco","Mongolia","Montenegro","Morocco","Mozambique","Myanmar","Namibia","Nepal","Netherlands","New Zealand","Nicaragua","Niger","Nigeria","North Macedonia","Norway","Oman","Pakistan","Palestine","Panama","Papua New Guinea","Paraguay","Peru","Philippines","Poland","Portugal","Qatar","Romania","Russia","Rwanda","Saudi Arabia","Senegal","Serbia","Seychelles","Sierra Leone","Singapore","Slovakia","Slovenia","Somalia","South Africa","South Korea","South Sudan","Spain","Sri Lanka","Sudan","Suriname","Sweden","Switzerland","Syria","Taiwan","Tajikistan","Tanzania","Thailand","Togo","Trinidad and Tobago","Tunisia","Turkey","Turkmenistan","Uganda","Ukraine","United Arab Emirates","United Kingdom","United States","Uruguay","Uzbekistan","Venezuela","Vietnam","Yemen","Zambia","Zimbabwe"];
const UI={English:{w:"What are we building today?",s:"Upload files, use voice mode, or export PDF, Word & Excel.",p:"Ask Bris AI...",n:"+ New Chat",m:"Memory Store",pr:"Profile & Photo",st:"Settings & Plans",c:"en-US"},Swahili:{w:"Tunajenga nini leo?",s:"Pakia hati, tumia sauti, au pakua PDF, Word na Excel.",p:"Uliza Bris AI...",n:"+ Mazungumzo Mapya",m:"Kumbukumbu",pr:"Wasifu",st:"Mipangilio",c:"sw-KE"},Luganda:{w:"Tukola ki leero?",s:"Teekako ebiwandiiko oba yogera mu ddoboozi.",p:"Buuza Bris AI...",n:"+ Emboozi Empya",m:"Ebikuumiddwa",pr:"Ebikukwatako",st:"Entegeka",c:"en-UG"},French:{w:"Que construisons-nous ?",s:"Importez des fichiers, parlez ou exportez en PDF, Word et Excel.",p:"Demandez à Bris AI...",n:"+ Nouvelle discussion",m:"Mémoire",pr:"Profil",st:"Paramètres",c:"fr-FR"},Arabic:{w:"ماذا نبني اليوم؟",s:"ارفع الملفات أو ابدأ محادثة صوتية.",p:"اسأل Bris AI...",n:"+ محادثة جديدة",m:"الذاكرة",pr:"الملف الشخصي",st:"الإعدادات",c:"ar-SA"},Spanish:{w:"¿Qué construimos hoy?",s:"Sube archivos, usa voz o exporta PDF, Word y Excel.",p:"Pregunta a Bris AI...",n:"+ Nuevo chat",m:"Memoria",pr:"Perfil",st:"Ajustes",c:"es-ES"},German:{w:"Was bauen wir heute?",s:"Dateien hochladen, Sprachmodus nutzen oder exportieren.",p:"Frage Bris AI...",n:"+ Neuer Chat",m:"Speicher",pr:"Profil",st:"Einstellungen",c:"de-DE"},Portuguese:{w:"O que vamos construir hoje?",s:"Envie arquivos, use voz ou exporte PDF, Word e Excel.",p:"Pergunte ao Bris AI...",n:"+ Novo chat",m:"Memória",pr:"Perfil",st:"Configurações",c:"pt-PT"},Chinese:{w:"今天构建什么？",s:"上传文件、语音对话或导出文档。",p:"询问 Bris AI...",n:"+ 新对话",m:"记忆库",pr:"个人资料",st:"设置",c:"zh-CN"},Hindi:{w:"आज हम क्या बना रहे हैं?",s:"फ़ाइलें अपलोड करें, वॉयस उपयोग करें या निर्यात करें।",p:"Bris AI से पूछें...",n:"+ नई चैट",m:"मेमोरी",pr:"प्रोफ़ाइल",st:"सेटिंग्स",c:"hi-IN"}};
const uid=localStorage.getItem("bris_uid")||("u_"+Math.random().toString(36).slice(2,11));localStorage.setItem("bris_uid",uid);
let cid=localStorage.getItem("bris_cid")||"",tier=localStorage.getItem("bris_tier")||"free",lang=localStorage.getItem("bris_lang")||"English",proj=localStorage.getItem("bris_project")||"General",att=null,busy=false,vOn=false,rec=null,mIdx=0,edEl=null;

async function init(){
  document.getElementById("pCo").innerHTML=`<option value="">Select Country...</option>`+CS.map(c=>`<option>${c}</option>`).join("");
  const sf=localStorage.getItem("bris_font");if(sf){aFn(sf);document.getElementById("sFn").value=sf}
  const sa=localStorage.getItem("bris_avatar");if(sa)document.getElementById("uAv").innerHTML=`<img src="${sa}">`;
  aLg(lang);uTi();uSb();
  try{
    const r=await fetch("/init",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid})});
    const d=await r.json(),u=d.user||{};
    if(u.name){localStorage.setItem("bris_name",u.name);document.getElementById("uNm").textContent=u.name.split(" ")[0];if(!sa)document.getElementById("uAv").textContent=u.name[0].toUpperCase()}
    if(u.project){proj=u.project;localStorage.setItem("bris_project",proj);document.getElementById("pBd").textContent=proj}
    if(u.lang){aLg(u.lang);localStorage.setItem("bris_lang",u.lang)}
    if(u.tier){tier=u.tier;localStorage.setItem("bris_tier",tier);uTi()}
    rChats(d.chats||[]);
    const th=d.thread||{};if(th.id){cid=th.id;localStorage.setItem("bris_cid",cid)}
    if(th.messages&&th.messages.length)rMsgs(th.messages);else showW();
  }catch(e){showW()}
}
function showW(){mIdx=0;const t=UI[lang]||UI.English;document.getElementById("ci").innerHTML=`<div class="wl" id="ws"><h1 id="uWt">${t.w}</h1><p id="uWs">${t.s}</p><div class="ch"><div class="cp" onclick="uPr('Build an Excel-ready CRM table with formulas')"><b>Excel CRM Template</b><div style="font-size:11px;color:var(--mu)">Contacts & formulas</div></div><div class="cp" onclick="uPr('Analyze the Electric Vehicle market opportunity')"><b>EV Market Analysis</b><div style="font-size:11px;color:var(--mu)">TCO & fleet strategy</div></div><div class="cp" onclick="uPr('Create a monthly cashflow tracker table')"><b>Financial Tracker</b><div style="font-size:11px;color:var(--mu)">Exportable sheet</div></div><div class="cp" onclick="uPr('Draft a B2B partnership proposal email')"><b>B2B Outreach Draft</b><div style="font-size:11px;color:var(--mu)">Executive pitch</div></div></div></div>`}
function rMsgs(ms){document.getElementById("ci").innerHTML="";mIdx=0;let lp="";ms.forEach(m=>{if(m.role==="user"){lp=m.content;addU(m.content,null,mIdx++)}else if(m.role==="assistant"){const ui=mIdx-1,ad=addA(mIdx++);ad.querySelector(".bb").innerHTML=md(m.content);enh(ad,m.content,lp,ui)}});sb()}
function rChats(cs){
  const bx=document.getElementById("cLs");bx.innerHTML="";
  if(!cs.length){bx.innerHTML=`<div style="font-size:12px;color:var(--mu);padding:8px">No saved chats yet.</div>`;return}
  cs.forEach(c=>{const r=document.createElement("div");r.className="ci-row"+(c.id===cid?" act":"");r.innerHTML=`<span class="ct" onclick="swTh('${c.id}')">${esc(c.title||"New Chat")}</span><div class="ca"><button onclick="rnTh('${c.id}','${esc(c.title||"New Chat")}')">✎</button><button onclick="dlTh('${c.id}')">✕</button></div>`;bx.appendChild(r)});
}
async function refChats(){const r=await fetch("/init",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid})});rChats((await r.json()).chats||[])}
async function swTh(id){if(busy)return;cid=id;localStorage.setItem("bris_cid",id);const r=await fetch("/switch-chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid:id})});const th=(await r.json()).thread||{};if(th.messages&&th.messages.length)rMsgs(th.messages);else showW();refChats();if(document.getElementById("dr").classList.contains("open"))tdr()}
async function rnTh(id,old){const nt=prompt("Rename chat:",old);if(!nt||!nt.trim())return;const r=await fetch("/chat-action",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid:id,action:"rename",title:nt.trim()})});rChats((await r.json()).chats||[])}
async function dlTh(id){const r=await fetch("/chat-action",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid:id,action:"delete"})});const cs=(await r.json()).chats||[];if(id===cid){if(cs.length)swTh(cs[0].id);else{cid="";localStorage.removeItem("bris_cid");showW()}}rChats(cs)}
function edProj(){document.getElementById("pBox").innerHTML=`<input class="pinp" id="ipInp" value="${esc(proj)}" onkeydown="if(event.key==='Enter')svProj()" onblur="svProj()">`;const i=document.getElementById("ipInp");i.focus();i.select()}
async function svProj(){const i=document.getElementById("ipInp");if(!i)return;proj=i.value.trim()||"General";localStorage.setItem("bris_project",proj);document.getElementById("pBox").innerHTML=`<div class="pbx" onclick="edProj()"><span id="pBd">${esc(proj)}</span><span style="color:var(--mu);font-size:11px">Edit</span></div>`;await fetch("/profile",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,project:proj})})}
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
function esc(s){return String(s).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]))}
function speakOut(tx,cb){if(!("speechSynthesis"in window)){if(cb)cb();return}speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(tx.replace(/[#*`|>_-]/g," "));const tc=(UI[lang]||UI.English).c,vs=speechSynthesis.getVoices(),m=vs.find(v=>v.lang.toLowerCase().startsWith(tc.slice(0,2).toLowerCase()));if(m)u.voice=m;u.lang=m?m.lang:tc;u.onend=u.onerror=()=>{if(cb)cb()};speechSynthesis.speak(u)}
function md(t){let h=esc(t).replace(/```(\w*)\n([\s\S]*?)```/g,(_,l,c)=>`<pre><code>${c.trim()}</code></pre>`).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/((?:\|.*\|\n?)+)/g,b=>{const ls=b.trim().split("\n").map(l=>l.trim()).filter(Boolean);if(ls.length<2||!ls[1].includes("---"))return b;const pr=r=>r.replace(/^\||\|$/g,"").split("|").map(c=>c.trim());return"<table><thead><tr>"+pr(ls[0]).map(x=>`<th>${x}</th>`).join("")+"</tr></thead><tbody>"+ls.slice(2).map(r=>"<tr>"+pr(r).map(c=>`<td>${c}</td>`).join("")+"</tr>").join("")+"</tbody></table>"});return`<p>${h.replace(/^### (.*)$/gm,'<h3>$1</h3>').replace(/^## (.*)$/gm,'<h2>$1</h2>').replace(/^# (.*)$/gm,'<h1>$1</h1>').replace(/\*\*(.*?)\*\*/g,'<b>$1</b>').replace(/^\s*[-*]\s+(.*)$/gm,'<li>$1</li>').replace(/(<li>.*<\/li>\n?)+/g,'<ul>$&</ul>').replace(/\n{2,}/g,'</p><p>').replace(/\n/g,'<br>')}</p>`}
document.getElementById("fi").addEventListener("change",e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{const im=f.type.startsWith("image/");att={name:f.name,b64:r.result.split(",")[1],im,url:im?r.result:null};document.getElementById("pn").textContent=f.name;const pi=document.getElementById("pi");if(im){pi.src=r.result;pi.style.display="block"}else pi.style.display="none";document.getElementById("pb").classList.add("show");uSb()};r.readAsDataURL(f)});
function cFl(){att=null;document.getElementById("fi").value="";document.getElementById("pb").classList.remove("show");uSb()}
function addU(t,f,idx){const w=document.getElementById("ws");if(w)w.remove();const d=document.createElement("div");d.className="msg user";d.dataset.idx=idx;d.dataset.raw=t;const mh=f?(f.im?`<img src="${f.url}">`:`<div style="font-size:11px;margin-bottom:4px;opacity:.8">${esc(f.name)}</div>`):"";d.innerHTML=`<div class="bb">${mh}<div class="utx">${esc(t)}</div></div><div class="ma"><button class="ab" onclick="opEd(this)">Edit</button></div>`;document.getElementById("ci").appendChild(d);sb();return d}
function addA(idx){const d=document.createElement("div");d.className="msg ai";d.dataset.idx=idx;d.innerHTML=`<div class="bb"><span style="color:var(--mu)">Thinking...</span></div>`;document.getElementById("ci").appendChild(d);sb();return d}
function opEd(b){edEl=b.closest(".msg");document.getElementById("eTx").value=edEl.dataset.raw||"";document.getElementById("eMd").classList.add("show")}
async function subEd(){const nt=document.getElementById("eTx").value.trim();if(!nt||!edEl)return;const idx=parseInt(edEl.dataset.idx||"0",10);edEl.dataset.raw=nt;edEl.querySelector(".utx").textContent=nt;let s=edEl.nextElementSibling;while(s){const n=s.nextElementSibling;s.remove();s=n}mIdx=idx+1;cMd();await runSt(nt,null,idx)}
function expDoc(html,title,ext){const dh=`<html><head><meta charset="utf-8"><style>body{font-family:Arial,sans-serif;line-height:1.6;padding:28px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #999;padding:7px}</style></head><body>${html}<hr><small>© 2026 Bris AI</small></body></html>`;if(ext==="pdf"){const w=window.open("","_blank");if(w){w.document.write(dh);w.document.close();setTimeout(()=>w.print(),300)}}else{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\uFEFF"+dh],{type:"application/msword"}));a.download=`Bris_${title}.doc`;a.click()}}
function enh(d,raw,pt,ui){const bb=d.querySelector(".bb");bb.querySelectorAll("table").forEach((tb,i)=>{if(tb.parentElement.classList.contains("tsc"))return;const bx=document.createElement("div");bx.className="tbx";const sc=document.createElement("div");sc.className="tsc";tb.parentNode.insertBefore(bx,tb);sc.appendChild(tb);bx.appendChild(sc);const br=document.createElement("div");br.className="tbar";br.innerHTML=`<span style="font-size:11px;color:var(--mu)">Excel Table</span>`;const bt=document.createElement("button");bt.className="dl";bt.textContent="Export .csv";bt.onclick=()=>{const rows=Array.from(tb.querySelectorAll("tr")).map(tr=>Array.from(tr.querySelectorAll("th,td")).map(td=>`"${td.innerText.replace(/"/g,'""')}"`).join(",")).join("\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\uFEFF"+rows],{type:"text/csv"}));a.download=`bris_${i+1}.csv`;a.click()};br.appendChild(bt);bx.appendChild(br)});const ac=document.createElement("div");ac.className="ma";const sp=document.createElement("button");sp.className="ab";sp.textContent="Listen";sp.onclick=()=>{if(speechSynthesis.speaking){speechSynthesis.cancel();sp.textContent="Listen";return}sp.textContent="Stop";speakOut(raw,()=>sp.textContent="Listen")};const cp=document.createElement("button");cp.className="ab";cp.textContent="Copy";cp.onclick=()=>{navigator.clipboard.writeText(raw);cp.textContent="Copied";setTimeout(()=>cp.textContent="Copy",1500)};const pf=document.createElement("button");pf.className="ab";pf.textContent="PDF";pf.onclick=()=>expDoc(bb.innerHTML,"Report","pdf");const wd=document.createElement("button");wd.className="ab";wd.textContent="Word";wd.onclick=()=>expDoc(bb.innerHTML,"Doc","doc");const rt=document.createElement("button");rt.className="ab";rt.textContent="Retry";rt.onclick=async()=>{d.remove();mIdx=ui+1;await runSt(pt,null,ui)};ac.append(sp,cp,pf,wd,rt);d.appendChild(ac)}
function sb(){const w=document.getElementById("cw");w.scrollTop=w.scrollHeight}
async function runSt(q,cf,tr=-1){busy=true;document.getElementById("sab").disabled=true;const ui=tr>=0?tr:mIdx-1,ad=addA(mIdx++),ab=ad.querySelector(".bb");let raw="";try{const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid,cid,q,tier,lang,trunc:tr,file_b64:cf?cf.b64:"",filename:cf?cf.name:""})});const rd=res.body.getReader(),dc=new TextDecoder();while(true){const{value,done}=await rd.read();if(done)break;for(const l of dc.decode(value,{stream:true}).split("\n")){if(!l.startsWith("data:"))continue;const p=l.slice(5).trim();if(p==="[DONE]")continue;try{const j=JSON.parse(p);if(j.cid&&!cid){cid=j.cid;localStorage.setItem("bris_cid",cid)}if(j.t){raw+=j.t;ab.innerHTML=md(raw);sb()}if(j.done)setTimeout(refChats,800)}catch(e){}}}enh(ad,raw,q,ui)}catch(e){ab.innerHTML=`<span style="color:#f87171">Connection error.</span>`}finally{busy=false;document.getElementById("sab").disabled=false;uSb();sb()}}
async function send(){if(busy)return;const i=document.getElementById("inp"),q=i.value.trim();if(!q&&!att)return;const cf=att;addU(q||"Analyze file",cf,mIdx++);i.value="";i.style.height="auto";cFl();await runSt(q||"Analyze file",cf,-1)}
async function nChat(){if(busy)return;const r=await fetch("/new-chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid})});const d=await r.json();cid=d.thread.id;localStorage.setItem("bris_cid",cid);rChats(d.chats||[]);showW();if(document.getElementById("dr").classList.contains("open"))tdr()}
function oVm(){const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR){alert("Use Chrome or Safari for Voice Mode.");return}vOn=true;document.getElementById("vo").classList.add("show");rVl()}
function cVm(){vOn=false;if(rec){try{rec.stop()}catch(e){}rec=null}speechSynthesis.cancel();document.getElementById("vo").classList.remove("show")}
function rVl(){if(!vOn)return;speechSynthesis.cancel();const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(rec){try{rec.stop()}catch(e){}}const orb=document.getElementById("vorb"),st=document.getElementById("vst"),tr=document.getElementById("vtr");orb.className="vorb ls
