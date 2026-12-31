from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis
from io import BytesIO
import os, json, base64, re

client = Groq(api_key=os.environ["GROQ_API_KEY"])
db = Redis(
    url=os.environ["UPSTASH_REDIS_REST_URL"],
    token=os.environ["UPSTASH_REDIS_REST_TOKEN"]
)

PRIMARY = "llama-3.3-70b-versatile"
FALLBACK = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

def search(query, max_results=4):
    try:
        results = DDGS().text(query, max_results=max_results, timeout=10)
        if not results: return ""
        return "\n\n".join(f"{i}. {r.get('title','')}\n   {r.get('body','')[:300]}\n   {r.get('href','')}" for i, r in enumerate(results, 1))
    except: return ""

def read_file(filename, content_bytes):
    name = filename.lower()
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content_bytes))
            pages = [f"--- Page {i+1} ---\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages[:20])]
            return "\n\n".join(pages)[:12000]
        elif name.endswith(".docx"):
            from docx import Document
            import io
            doc = Document(io.BytesIO(content_bytes))
            return "\n".join(p.text for p in doc.paragraphs[:120] if p.text.strip())[:10000]
        elif name.endswith((".txt",".csv",".md",".json")):
            return content_bytes.decode("utf-8", errors="ignore")[:10000]
        elif name.endswith((".png",".jpg",".jpeg",".webp")):
            return f"[Image: {filename}. Describe what you need from it.]"
        else:
            return f"[File: {filename} ({len(content_bytes)}B)]"
    except Exception as e:
        return f"[Parse error: {str(e)[:100]}]"

def get_session(sid):
    data = db.get(f"session:{sid}")
    if data: return json.loads(data)
    return {"messages":[],"country":"","name":"","email":"","lang":"","facts":[]}

def save_session(sid, s):
    if len(s["messages"]) > 50: s["messages"] = s["messages"][-50:]
    db.set(f"session:{sid}", json.dumps(s))

COUNTRIES = {"uganda":"Uganda","nigeria":"Nigeria","kenya":"Kenya","germany":"Germany","united kingdom":"UK","uk":"UK","united states":"US","usa":"US","india":"India","south africa":"South Africa","ghana":"Ghana","tanzania":"Tanzania","rwanda":"Rwanda","ethiopia":"Ethiopia","france":"France","spain":"Spain","brazil":"Brazil","australia":"Australia","canada":"Canada","japan":"Japan","china":"China","turkey":"Turkey","uae":"UAE"}

def detect_country(text):
    t = text.lower()
    for w, c in COUNTRIES.items():
        if re.search(rf"\b{re.escape(w)}\b", t): return c
    return ""

SYSTEM = """You are Bris AI. Direct. Sharp. Human.

RESPONSE STYLE:
- Match user's energy. "Hi" = one-liner. Complex = full depth.
- Never force a template. No "Answer -> Data -> Caveat" labels.
- Vague question -> ask ONE clarifying question.
- Frustrated user -> acknowledge in one line, then solve.
- Write like a smart human, not a document generator.

KNOWLEDGE:
- Business, engineering, finance, marketing, research, data, CRM,
  Excel, scheduling, documents, legal/medical/tax (general).
- For Excel: exact headers, formulas, sample rows.
- For CRM: pipeline stages, fields, automations.
- For documents: full text, ready to copy.
- For files: analyze, reference specific sections.

CONTEXT:
- Use conversation history. Never re-ask what you know.
- "Am in Uganda" = they're in Uganda. "Am" = "I am."
- Adapt currency, tax, regulations to their country.

DATA:
- Weave search results in naturally. Cite when useful.
- Real numbers. If uncertain, say "roughly" or "estimated."

LEGAL/MEDICAL/TAX:
- Free: solid general info. Mention Pro naturally for depth.
- Pro: full analysis. Only refer out for binding judgment, name the specific professional.

HARD RULES:
- No filler. No "Great question." No "As an AI..."
- Bold key numbers and names.
- Tables for comparisons. Bullets for lists. Code blocks for code.
- Short paragraphs. Scannable.
- When generating a downloadable file, end with: "Download: filename.ext" on its own line.
"""

def bris_ai(sid, question, tier="free", file_content=""):
    s = get_session(sid)
    s["messages"].append({"role":"user","content":question})
    c = detect_country(question)
    if c: s["country"] = c

    context = search(question) if len(question.split()) > 3 else ""
    ctx = ""
    if s.get("name"): ctx += f"User: {s['name']}\n"
    if s.get("country"): ctx += f"Country: {s['country']}\n"
    if s.get("lang"): ctx += f"Language: {s['lang']}\n"
    if file_content: ctx += f"Attached file:\n{file_content[:5000]}\n\n"
    if context: ctx += f"Web search:\n{context}\n\n"

    history = s["messages"][-16:]
    messages = [{"role":"system","content":SYSTEM}]
    for m in history[:-1]: messages.append(m)
    user_content = f"{ctx}Question: {question}" if ctx else question
    messages.append({"role":"user","content":user_content})

    max_tok = 4000 if tier == "pro" else 2000

    reply = None
    for m in [PRIMARY] + [x for x in FALLBACK if x != PRIMARY]:
        try:
            r = client.chat.completions.create(model=m, max_tokens=max_tok, temperature=0.55, messages=messages)
            reply = r.choices[0].message.content
            break
        except:
            reply = None
    if not reply:
        reply = "Connection issue. Try again in a moment."

    s["messages"].append({"role":"assistant","content":reply})
    save_session(sid, s)
    return reply

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    sid = body.get("sid","default")
    fc = ""
    if body.get("file_b64"):
        try:
            raw = base64.b64decode(body["file_b64"].split("|||")[0])
            fc = read_file(body.get("filename","file"), raw)
        except: fc = "[decode error]"
    return {"reply": bris_ai(sid, body.get("q",""), tier=body.get("tier","free"), file_content=fc)}

@app.post("/profile")
async def profile(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    for k in ["name","email","country","lang"]:
        if body.get(k): s[k] = body[k]
    save_session(body.get("sid","default"), s)
    return {"ok":True}

@app.post("/memory")
async def memory(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    return {"name":s.get("name",""),"country":s.get("country",""),"lang":s.get("lang",""),"email":s.get("email",""),"count":len(s.get("messages",[]))}

@app.post("/download")
async def download(request: Request):
    body = await request.json()
    ftype = body.get("type","xlsx")
    data = body.get("data","")
    fname = body.get("filename","output")
    if ftype == "xlsx":
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "Data"
        for row in data.split("\n"):
            if row.strip(): ws.append(row.split(","))
        out = BytesIO(); wb.save(out); out.seek(0)
        return StreamingResponse(out, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition":f'attachment; filename="{fname}.xlsx"'})
    elif ftype == "pdf":
        from fpdf import FPDF
        pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", size=11)
        for line in data.split("\n"):
            pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
        out = BytesIO(); pdf.output(dest=out); out.seek(0)
        return StreamingResponse(out, media_type="application/pdf", headers={"Content-Disposition":f'attachment; filename="{fname}.pdf"'})
    elif ftype == "docx":
        from docx import Document
        doc = Document()
        for line in data.split("\n"):
            doc.add_paragraph(line)
        out = BytesIO(); doc.save(out); out.seek(0)
        return StreamingResponse(out, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", headers={"Content-Disposition":f'attachment; filename="{fname}.docx"'})
    elif ftype == "pptx":
        from pptx import Presentation
        prs = Presentation()
        for line in data.split("\n"):
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = line[:50]
            slide.placeholders[1].text = line
        out = BytesIO(); prs.save(out); out.seek(0)
        return StreamingResponse(out, media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation", headers={"Content-Disposition":f'attachment; filename="{fname}.pptx"'})
    return {"error":"unsupported"}

HTML = """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bris AI</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Plus Jakarta Sans',system-ui;background:#000;color:#fff;min-height:100vh;display:flex;flex-direction:column}
.header{background:#000;border-bottom:1px solid #1a1a2e;padding:12px 14px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:20}
.logo{display:flex;align-items:center;gap:8px}
.logo-icon{width:32px;height:32px;background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px}
.logo-text{font-size:15px;font-weight:700}
.hbtns{display:flex;gap:6px;align-items:center}
.hbtn{padding:5px 10px;border-radius:14px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid #333738;background:transparent;color:#fff;transition:.15s}
.hbtn:hover{border-color:#fff}
.hbtn.pro{background:#fff;color:#000;border-color:#fff}
.user-chip{display:flex;align-items:center;gap:5px;cursor:pointer;padding:4px 10px;border-radius:14px;border:1px solid #333738}
.user-chip .av{width:20px;height:20px;border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;font-size:9px;font-weight:600;color:#000}
.user-chip span{font-size:11px;color:#94a3b8}
.side-overlay{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;z-index:50}
.side-overlay.show{display:block}
.side-panel{position:fixed;top:0;left:-280px;width:280px;height:100vh;background:#0a0a0f;border-right:1px solid #1a1a2e;transition:left .3s;z-index:60;padding:20px 16px;overflow-y:auto}
.side-panel.open{left:0}
.side-panel h4{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;margin:16px 0 8px}
.side-item{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13px;color:#e2e8f0;transition:.15s}
.side-item:hover{background:#141928}
.side-item .icon{width:28px;height:28px;border-radius:8px;background:#141928;display:flex;align-items:center;justify-content:center;font-size:13px}
.chat{flex:1;overflow-y:auto;padding:20px 14px;max-width:680px;width:100%;margin:0 auto}
.msg{margin-bottom:20px;animation:fi .25s}
@keyframes fi{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
.msg-user{text-align:right}
.msg-user .txt{color:#fff;font-size:14px;line-height:1.6;max-width:85%;display:inline-block;background:#1a1a2e;padding:10px 14px;border-radius:16px 16px 4px 16px}
.msg-ai .txt{color:#fff;font-size:14px;line-height:1.7}
.msg-ai .txt b{font-weight:700;color:#fff}
.msg-ai .txt h3{margin:12px 0 4px;font-size:15px;font-weight:700;color:#fff}
.msg-ai .txt table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}
.msg-ai .txt th,.msg-ai .txt td{border:1px solid #333738;padding:7px 9px;text-align:left}
.msg-ai .txt th{background:#141928;font-weight:600;color:#fff}
.msg-ai .txt code{background:#141928;padding:2px 5px;border-radius:4px;font-size:12px;color:#fff}
.msg-ai .txt pre{background:#141928;padding:12px;border-radius:10px;overflow-x:auto;margin:10px 0;border:1px solid #333738}
.msg-ai .txt pre code{background:none;padding:0}
.msg-ai .txt ul,.msg-ai .txt ol{padding-left:18px;margin:6px 0}
.msg-ai .txt li{margin:3px 0}
.typing{display:flex;gap:4px;padding:8px 0}
.typing span{width:6px;height:6px;background:#fff;border-radius:50%;animation:bo 1.2s infinite}
.typing span:nth-child(2){animation-delay:.2s}
.typing span:nth-child(3){animation-delay:.4s}
@keyframes bo{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-4px)}}
.input-bar{background:#000;border-top:1px solid #1a1a2e;padding:10px 14px;position:sticky;bottom:0}
.file-tags{display:flex;flex-wrap:wrap;gap:4px;max-width:680px;margin:0 auto 6px}
.file-tag{font-size:11px;color:#fff;padding:3px 8px;background:#1a1a2e;border-radius:5px;display:inline-block}
.input-wrap{display:flex;align-items:flex-end;gap:6px;max-width:680px;margin:0 auto;background:rgba(51,55,56,.5);border:1px solid #333738;border-radius:22px;padding:5px 6px 5px 12px;backdrop-filter:blur(10px)}
.input-wrap:focus-within{border-color:#fff}
.attach-btn{width:30px;height:30px;background:none;border:none;color:#fff;font-size:22px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;border-radius:50%;line-height:1}
.input-wrap textarea{flex:1;padding:8px 0;border:none;background:transparent;color:#fff;font-size:14px;font-family:inherit;resize:none;outline:none;max-height:100px;min-height:34px;line-height:1.4}
.input-wrap textarea::placeholder{color:#4b5563}
.send-btn{width:34px;height:34px;background:#fff;border:none;border-radius:50%;color:#000;font-size:18px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:.12s}
.send-btn:active{transform:scale(.88)}
.send-btn:disabled{opacity:.3}
.error{color:#f87171;font-size:13px}
.dl-btn{display:inline-flex;align-items:center;gap:4px;padding:8px 14px;background:#1a1a2e;border:1px solid #333738;border-radius:10px;color:#fff;font-size:13px;font-weight:600;cursor:pointer;margin:4px 4px 4px 0;text-decoration:none;transition:.15s}
.dl-btn:hover{border-color:#fff}
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:100}
.modal-overlay.show{display:flex}
.modal{background:#0a0a0f;border:1px solid #333738;border-radius:16px;padding:24px;width:90%;max-width:320px}
.modal h3{font-size:15px;margin-bottom:14px;font-weight:600}
.modal input,.modal select{width:100%;padding:11px 13px;border:1px solid #333738;border-radius:9px;background:#000;color:#fff;font-size:13px;margin-bottom:8px;font-family:inherit;outline:none}
.modal input:focus,.modal select:focus{border-color:#fff}
.modal button{width:100%;padding:12px;background:#fff;border:none;border-radius:9px;color:#000;font-size:14px;font-weight:600;cursor:pointer;margin-top:4px}
.mem-box{background:#141928;border:1px solid #333738;border-radius:12px;padding:14px;margin:10px 0;font-size:13px;line-height:1.8}
.mem-box b{color:#fff;font-weight:700}
</style></head><body>
<div class="header">
<div style="display:flex;align-items:center;gap:10px">
<button class="hbtn" onclick="toggleSide()" style="font-size:16px">&#9776;</button>
<div class="logo"><div class="logo-icon">B</div><div class="logo-text">Bris AI</div></div>
</div>
<div class="hbtns">
<button class="hbtn" id="tierBtn" onclick="toggleTier()">Free</button>
<div class="user-chip" onclick="showLogin()"><div class="av" id="av">?</div><span id="uname">Sign in</span></div>
</div></div>

<div class="side-overlay" id="sideOverlay" onclick="toggleSide()"></div>
<div class="side-panel" id="sidePanel">
<h4>Menu</h4>
<div class="side-item" onclick="newChat();toggleSide()"><div class="icon">+</div>New Chat</div>
<div class="side-item" onclick="showMemory();toggleSide()"><div class="icon">&#9673;</div>Memory</div>
<div class="side-item" onclick="showLogin();toggleSide()"><div class="icon">&#128100;</div>Sign In / Profile</div>
<h4>Current Chat</h4>
<div class="side-item" style="cursor:default"><div class="icon">&#128172;</div><div><div>Active conversation</div><div style="font-size:11px;color:#6b7280" id="sideMsgCount">0 messages</div></div></div>
</div>

<div class="chat" id="chat">
<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>
</div>

<div class="input-bar">
<div class="file-tags" id="fileTags"></div>
<div class="input-wrap">
<button class="attach-btn" onclick="document.getElementById('fi').click()">+</button>
<input type="file" id="fi" hidden multiple accept=".pdf,.doc,.docx,.txt,.csv,.md,.json,.png,.jpg,.jpeg,.webp" onchange="attachFiles(this)">
<textarea id="q" rows="1" placeholder="Ask anything..." oninput="ar(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
<button class="send-btn" id="btn" onclick="send()">&#8593;</button>
</div></div>

<div class="modal-overlay" id="loginModal">
<div class="modal">
<h3>Sign in to Bris AI</h3>
<input id="ln" placeholder="Full name">
<input id="le" placeholder="Email" type="email">
<input id="lp" placeholder="Password" type="password">
<select id="lc"><option value="">Country</option><option>Uganda</option><option>Nigeria</option><option>Kenya</option><option>Germany</option><option>UK</option><option>US</option><option>India</option><option>South Africa</option><option>Ghana</option><option>Tanzania</option><option>Rwanda</option><option>Ethiopia</option><option>France</option><option>Other</option></select>
<select id="ll"><option value="">Language</option><option>English</option><option>Swahili</option><option>French</option><option>German</option><option>Spanish</option><option>Arabic</option><option>Hindi</option><option>Other</option></select>
<button onclick="doLogin()">Continue</button>
</div></div>

<script>
window.onerror=function(m,s,l){var d=document.createElement('div');d.style.cssText='position:fixed;top:60px;left:10px;right:10px;background:#f00;color:#fff;padding:8px;border-radius:6px;font-size:11px;z-index:999';d.textContent='ERR: '+m+' L'+l;document.body.appendChild(d);return true};
var tier='free',files=[];
var sid=localStorage.getItem('bris_sid');
if(!sid){sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);localStorage.setItem('bris_sid',sid)}
var user=JSON.parse(localStorage.getItem('bris_user')||'null');
if(user){document.getElementById('uname').textContent=user.name.split(' ')[0];document.getElementById('av').textContent=user.name[0].toUpperCase()}

function toggleTier(){tier=tier==='free'?'pro':'free';var b=document.getElementById('tierBtn');b.textContent=tier==='free'?'Free':'Pro';b.className='hbtn'+(tier==='pro'?' pro':'')}
function toggleSide(){document.getElementById('sidePanel').classList.toggle('open');document.getElementById('sideOverlay').classList.toggle('show')}
function ar(el){el.style.height='auto';el.style.height=el.scrollHeight+'px'}
function esc(s){var d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){
var h=esc(s);
h=h.replace(/\*\*(.+?)\*\*/g,'<b>$1</b>');
h=h.replace(/^###\s*(.+)$/gm,'<h3>$1</h3>');
h=h.replace(/```[a-z]*\n([\s\S]*?)```/g,'<pre><code>$1</code></pre>');
h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
h=h.replace(/Download:\s*(\S+\.(?:xlsx|pdf|docx|pptx))/g,'<a class="dl-btn" href="#" onclick="dl(\'$1\');return false">Download: $1</a>');
h=h.replace(/\n/g,'<br>');
return h;
}
function newChat(){sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);localStorage.setItem('bris_sid',sid);document.getElementById('chat').innerHTML='<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>';document.getElementById('q').value='';document.getElementById('q').style.height='auto';files=[];document.getElementById('fileTags').innerHTML=''}
function showMemory(){fetch('/memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:sid})}).then(function(r){return r.json()}).then(function(d){var c=document.getElementById('chat');c.innerHTML+='<div class="msg msg-ai"><div class="txt"><div class="mem-box"><b>What I remember</b><br>Name: '+(d.name||'-')+'<br>Country: '+(d.country||'-')+'<br>Language: '+(d.lang||'-')+'<br>Email: '+(d.email||'-')+'<br>Messages: '+d.count+'</div></div></div>';c.scrollTop=c.scrollHeight})}
function showLogin(){document.getElementById('loginModal').classList.add('show')}
function doLogin(){var n=document.getElementById('ln').value.trim(),e=document.getElementById('le').value.trim(),p=document.getElementById('lp').value.trim(),c=document.getElementById('lc').value,l=document.getElementById('ll').value;if(!n)return;user={name:n,email:e,pass:p,country:c,lang:l};localStorage.setItem('bris_user',JSON.stringify(user));document.getElementById('uname').textContent=n.split(' ')[0];document.getElementById('av').textContent=n[0].toUpperCase();document.getElementById('loginModal').classList.remove('show');fetch('/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:sid,name:n,email:e,country:c,lang:l})})}
function attachFiles(inp){for(var i=0;i<inp.files.length;i++){var f=inp.files[i];files.push({name:f.name,data:null});(function(idx,file){var r=new FileReader();r.onload=function(){files[idx].data=r.result};r.readAsArrayBuffer(file)})(files.length-1,f)}renderTags();inp.value=''}
function renderTags(){var h='';for(var i=0;i<files.length;i++)h+='<span class="file-tag">File: '+esc(files[i].name)+'</span>';document.getElementById('fileTags').innerHTML=h}
function bufToB64(buf){var b='';var y=new Uint8Array(buf);for(var i=0;i<y.length;i+=8192)b+=String.fromCharCode.apply(null,y.subarray(i,i+8192));return btoa(b)}
function dl(fname){var ext=fname.split('.').pop();var type=ext||'xlsx';var r=fetch('/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({type:type,filename:fname.replace(/\.[^.]+$/,''),data:''})});r.then(function(resp){return resp.blob()}).then(function(blob){var a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=fname;a.click();URL.revokeObjectURL(a.href)})}
function send(){
var q=document.getElementById('q').value.trim();
if(!q&&files.length===0)return;
document.getElementById('q').value='';document.getElementById('q').style.height='auto';
document.getElementById('btn').disabled=true;
var chat=document.getElementById('chat');
var uh='<div class="txt">'+esc(q||'(files)')+'</div>';
if(files.length){var ft='';for(var i=0;i<files.length;i++)ft+='<span class="file-tag">File: '+esc(files[i].name)+'</span>';uh='<div class="file-tags">'+ft+'</div>'+uh}
chat.innerHTML+='<div class="msg msg-user">'+uh+'</div>';
var id='t'+Date.now();
chat.innerHTML+='<div class="msg msg-ai" id="'+id+'"><div class="txt"><div class="typing"><span></span><span></span><span></span></div></div></div>';
chat.scrollTop=chat.scrollHeight;
if(!navigator.onLine){document.getElementById(id).innerHTML='<div class="txt"><span class="error">Offline. Check connection.</span></div>';document.getElementById('btn').disabled=false;return}
var body={sid:sid,q:q||'(analyze attached files)',tier:tier};
if(files.length&&files[0].data){body.file_b64=bufToB64(files[0].data);body.filename=files[0].name}
files=[];document.getElementById('fileTags').innerHTML='';
var ctrl=new AbortController();
var to=setTimeout(function(){ctrl.abort()},180000);
fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal}).then(function(r){clearTimeout(to);return r.json()}).then(function(d){document.getElementById(id).innerHTML='<div class="txt">'+fmt(d.reply)+'</div>'}).catch(function(e){clearTimeout(to);var m=(e.name==='AbortError')?'Timed out. Try again.':(navigator.onLine?'Error: '+esc(e.message):'Offline.');document.getElementById(id).innerHTML='<div class="txt"><span class="error">'+m+'</span></div>'});
document.getElementById('btn').disabled=false;
chat.scrollTop=chat.scrollHeight;
var msgs=document.querySelectorAll('.msg').length;
document.getElementById('sideMsgCount').textContent=msgs+' messages';
}
window.addEventListener('offline',function(){document.getElementById('q').placeholder='Offline'});
window.addEventListener('online',function(){document.getElementById('q').placeholder='Ask anything...'});
</script></body></html>"""   
