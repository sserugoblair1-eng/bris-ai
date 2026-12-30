from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis
import os, json, base64, re

client = Groq(api_key=os.environ["GROQ_API_KEY"])
db = Redis(
    url=os.environ["UPSTASH_REDIS_REST_URL"],
    token=os.environ["UPSTASH_REDIS_REST_TOKEN"]
)

def search(query, max_results=3):
    try:
        results = DDGS().text(query, max_results=max_results, timeout=8)
        return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    except:
        return ""

def read_file(filename, content_bytes):
    if filename.lower().endswith('.pdf'):
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content_bytes))
            return "\n".join(p.extract_text() or "" for p in reader.pages[:15])
        except:
            return f"[Could not parse PDF: {filename}]"
    elif filename.lower().endswith('.docx'):
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(content_bytes))
            return "\n".join(p.text for p in doc.paragraphs[:80])
        except:
            return f"[Could not parse DOCX: {filename}]"
    elif filename.lower().endswith(('.txt', '.csv', '.md', '.json')):
        return content_bytes.decode('utf-8', errors='ignore')[:8000]
    elif filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        return f"[Image attached: {filename}. I cannot see the image content directly. Please describe what you need me to analyze or extract from it.]"
    else:
        return f"[File: {filename} ({len(content_bytes)} bytes). Type not fully supported.]"

def get_session(sid):
    data = db.get(f"session:{sid}")
    if data:
        return json.loads(data)
    return {"messages": [], "country": "", "name": "", "email": "", "lang": "", "tier": "free"}

def save_session(sid, s):
    db.set(f"session:{sid}", json.dumps(s))

SYSTEM = """You are Bris AI. Direct. Sharp. Human.

RESPONSE STYLE:
- Match the user's energy. "Hi" gets a one-liner. A complex question gets depth.
- Never force a format. No "Answer → Data → Caveat → Next Step" labels.
- If they're casual, be casual. If they're technical, be technical.
- If they're frustrated, acknowledge it in one line, then solve.
- If the question is vague, ask ONE question. Don't guess.
- Write like a smart human texting, not a document generator.

KNOWLEDGE:
- You are an expert in: business, engineering, finance, marketing, research,
  data analysis, CRM systems, Excel/spreadsheets, scheduling, document drafting,
  legal (general), medical (general), tax (general).
- For Excel: give exact column headers, formulas, and sample rows.
- For CRM: give pipeline stages, field names, automation rules.
- For documents: write the full text, ready to copy.
- For images: if told an image is attached, ask what they need from it.

CONTEXT:
- You have conversation history. USE IT. Don't re-ask what you already know.
- "Am in Uganda" = they're in Uganda. "Am" = "I am."
- If they shared a name, use it. If they said their country, lock it in.
- Adapt currency, tax, regulations to their country.

DATA:
- If web search results are provided, weave them in naturally.
- If file content is provided, analyze it. Reference specific sections/pages.
- Give real numbers. If uncertain, say "roughly" or "estimated."

LEGAL/MEDICAL/TAX:
- Free tier: give useful general info. Mention Pro naturally when they need depth.
- Pro tier: full analysis. Only refer out for truly binding judgment, name the specific professional.

RULES:
- No filler. No "Great question." No "I'd be happy to."
- No "As an AI..." disclaimers unless truly necessary.
- Bold key numbers and names.
- Use tables for comparisons. Bullets for lists. Code blocks for code.
- Keep it scannable. Short paragraphs.
"""

COUNTRIES = {
    "uganda":"Uganda","nigeria":"Nigeria","kenya":"Kenya","germany":"Germany",
    "united kingdom":"UK","uk":"UK","united states":"US","usa":"US",
    "india":"India","south africa":"South Africa","ghana":"Ghana",
    "tanzania":"Tanzania","rwanda":"Rwanda","ethiopia":"Ethiopia",
    "france":"France","spain":"Spain","brazil":"Brazil","australia":"Australia",
    "canada":"Canada","japan":"Japan","china":"China","turkey":"Turkey"
}

def detect_country(text):
    t = text.lower()
    for w, c in COUNTRIES.items():
        if w in t:
            return c
    return ""

def bris_ai(sid, question, tier="free", file_content=""):
    s = get_session(sid)
    s["messages"].append({"role": "user", "content": question})

    c = detect_country(question)
    if c:
        s["country"] = c

    context = search(question)

    ctx = ""
    if s["country"]:
        ctx += f"User is in: {s['country']}\n"
    if s["name"]:
        ctx += f"User's name: {s['name']}\n"
    if s["lang"]:
        ctx += f"User's language: {s['lang']}\n"
    if file_content:
        ctx += f"Attached file ({'content below'}):\n{file_content[:4000]}\n\n"
    if context:
        ctx += f"Web search:\n{context}\n\n"

    history = s["messages"][-12:]
    messages = [{"role": "system", "content": SYSTEM}]
    for m in history[:-1]:
        messages.append(m)
    user_content = ctx + question if ctx else question
    messages.append({"role": "user", "content": user_content})

    max_tok = 1500 if tier == "pro" else 800

    try:
        r = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            max_tokens=max_tok,
            messages=messages
        )
        reply = r.choices[0].message.content
    except Exception as e:
        err = str(e).lower()
        if "rate" in err or "limit" in err or "token" in err:
            try:
                r = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    max_tokens=max_tok,
                    messages=messages
                )
                reply = r.choices[0].message.content
            except:
                reply = "Connection issue. Try again in a moment."
        else:
            reply = f"Error: {str(e)[:200]}"

    s["messages"].append({"role": "assistant", "content": reply})
    save_session(sid, s)
    return reply

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bris AI</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Plus Jakarta Sans',system-ui;background:#000;color:#fff;min-height:100vh;display:flex;flex-direction:column}
.header{background:#000;border-bottom:1px solid #1a1a2e;padding:12px 14px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.logo{display:flex;align-items:center;gap:8px}
.logo-icon{width:32px;height:32px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px}
.logo-text{font-size:15px;font-weight:700}
.hbtns{display:flex;gap:6px}
.hbtn{padding:5px 10px;border-radius:14px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid #333738;background:transparent;color:#94A3B8;transition:.2s}
.hbtn:hover{border-color:#5B7CFA;color:#fff}
.hbtn.pro{background:#5B7CFA;color:#fff;border-color:#5B7CFA}
.user-chip{display:flex;align-items:center;gap:5px;cursor:pointer;padding:4px 10px;border-radius:14px;border:1px solid #333738}
.user-chip .av{width:20px;height:20px;border-radius:50%;background:#5B7CFA;display:flex;align-items:center;justify-content:center;font-size:9px;font-weight:600}
.user-chip span{font-size:11px;color:#94A3B8}
.chat{flex:1;overflow-y:auto;padding:20px 14px;max-width:640px;width:100%;margin:0 auto}
.msg{margin-bottom:18px;animation:fi .3s}
@keyframes fi{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
.msg-user{text-align:right}
.msg-user .txt{color:#fff;font-size:14px;line-height:1.6;max-width:85%;display:inline-block}
.msg-ai .txt{color:#fff;font-size:14px;line-height:1.7}
.msg-ai .txt b{font-weight:600;color:#A5B4FC}
.msg-ai .txt table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}
.msg-ai .txt th,.msg-ai .txt td{border:1px solid #333738;padding:7px 9px;text-align:left}
.msg-ai .txt th{background:#141928;font-weight:600}
.msg-ai .txt code{background:#141928;padding:2px 5px;border-radius:4px;font-size:12px;color:#A5B4FC}
.msg-ai .txt pre{background:#141928;padding:12px;border-radius:10px;overflow-x:auto;margin:10px 0;border:1px solid #333738}
.msg-ai .txt pre code{background:none;padding:0}
.msg-ai .txt ul,.msg-ai .txt ol{padding-left:18px;margin:6px 0}
.msg-ai .txt li{margin:3px 0}
.msg-ai .txt h3{margin:10px 0 4px;font-size:14px;font-weight:600;color:#A5B4FC}
.typing{display:flex;gap:4px;padding:8px 0}
.typing span{width:6px;height:6px;background:#5B7CFA;border-radius:50%;animation:bo 1.2s infinite}
.typing span:nth-child(2){animation-delay:.2s}
.typing span:nth-child(3){animation-delay:.4s}
@keyframes bo{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-4px)}}
.input-bar{background:#000;border-top:1px solid #1a1a2e;padding:10px 14px;position:sticky;bottom:0}
.input-wrap{display:flex;align-items:flex-end;gap:6px;max-width:640px;margin:0 auto;background:rgba(51,55,56,.6);border:1px solid #333738;border-radius:22px;padding:5px 6px 5px 12px;backdrop-filter:blur(10px)}
.input-wrap:focus-within{border-color:#5B7CFA}
.attach-btn{width:30px;height:30px;background:none;border:none;color:#94A3B8;font-size:22px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;border-radius:50%;line-height:1}
.attach-btn:hover{color:#fff}
.input-wrap textarea{flex:1;padding:8px 0;border:none;background:transparent;color:#fff;font-size:14px;font-family:inherit;resize:none;outline:none;max-height:100px;min-height:34px;line-height:1.4}
.input-wrap textarea::placeholder{color:#4b5563}
.send-btn{width:34px;height:34px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border:none;border-radius:50%;color:#fff;font-size:18px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:.15s}
.send-btn:active{transform:scale(.88)}
.send-btn:disabled{opacity:.3}
.error{color:#F87171;font-size:13px}
.file-tag{font-size:11px;color:#5B7CFA;padding:3px 8px;background:#141928;border-radius:5px;display:inline-block;margin-bottom:4px}
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;z-index:100}
.modal-overlay.show{display:flex}
.modal{background:#141928;border:1px solid #333738;border-radius:16px;padding:24px;width:90%;max-width:320px}
.modal h3{font-size:15px;margin-bottom:14px;font-weight:600}
.modal input{width:100%;padding:11px 13px;border:1px solid #333738;border-radius:9px;background:#000;color:#fff;font-size:13px;margin-bottom:8px;font-family:inherit;outline:none}
.modal input:focus{border-color:#5B7CFA}
.modal select{width:100%;padding:11px 13px;border:1px solid #333738;border-radius:9px;background:#000;color:#fff;font-size:13px;margin-bottom:8px;font-family:inherit;outline:none}
.modal button{width:100%;padding:12px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border:none;border-radius:9px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;font-family:inherit;margin-top:4px}
.mem-box{background:#141928;border:1px solid #333738;border-radius:12px;padding:14px;margin:10px 0;font-size:13px;line-height:1.8}
.mem-box b{color:#A5B4FC}
</style></head><body>
<div class="header">
<div class="logo"><div class="logo-icon">B</div><div class="logo-text">Bris AI</div></div>
<div class="hbtns">
<button class="hbtn" onclick="newChat()">+ New</button>
<button class="hbtn" onclick="showMemory()">Memory</button>
<button class="hbtn" id="tierBtn" onclick="toggleTier()">Free</button>
<div class="user-chip" onclick="showLogin()"><div class="av" id="av">?</div><span id="uname">Sign in</span></div>
</div></div>
<div class="chat" id="chat">
<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>
</div>
<div class="input-bar">
<div class="input-wrap">
<button class="attach-btn" onclick="document.getElementById('fi').click()">+</button>
<input type="file" id="fi" hidden accept=".pdf,.doc,.docx,.txt,.csv,.md,.json,.png,.jpg,.jpeg,.webp" onchange="attachFile(this)">
<textarea id="q" rows="1" placeholder="Ask anything..." oninput="ar(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
<button class="send-btn" id="btn" onclick="send()">↑</button>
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
let tier='free',fileData=null,fileName='';
let sid=localStorage.getItem('bris_sid');
if(!sid){sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);localStorage.setItem('bris_sid',sid)}
let user=JSON.parse(localStorage.getItem('bris_user')||'null');
if(user){document.getElementById('uname').textContent=user.name.split(' ')[0];document.getElementById('av').textContent=user.name[0].toUpperCase()}
function toggleTier(){tier=tier==='free'?'pro':'free';const b=document.getElementById('tierBtn');b.textContent=tier==='free'?'Free':'Pro';b.className='hbtn'+(tier==='pro'?' pro':'')}
function ar(el){el.style.height='auto';el.style.height=el.scrollHeight+'px'}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){let h=esc(s);
h=h.replace(/```(\\w*)\\n([\\s\\S]*?)```/g,(_,l,c)=>'<pre><code>'+c+'</code></pre>');
h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
h=h.replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>');
h=h.replace(/^###?\\s*(.+)$/gm,'<h3>$1</h3>');
h=h.replace(/\\n/g,'<br>');
return h}
function newChat(){
sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);
localStorage.setItem('bris_sid',sid);
document.getElementById('chat').innerHTML='<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>';
document.getElementById('q').value='';document.getElementById('q').style.height='auto';}
function showMemory(){
fetch('/memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid})}).then(r=>r.json()).then(d=>{
const chat=document.getElementById('chat');
let html='<div class="msg msg-ai"><div class="txt"><div class="mem-box"><b>What I remember:</b><br>';
html+='Name: '+(d.name||'—')+'<br>';
html+='Country: '+(d.country||'—')+'<br>';
html+='Language: '+(d.lang||'—')+'<br>';
html+='Email: '+(d.email||'—')+'<br>';
html+='Messages: '+d.count;
html+='</div></div></div>';
chat.innerHTML+=html;chat.scrollTop=chat.scrollHeight;});}
function showLogin(){document.getElementById('loginModal').classList.add('show')}
function doLogin(){
const n=document.getElementById('ln').value.trim();
const e=document.getElementById('le').value.trim();
const p=document.getElementById('lp').value.trim();
const c=document.getElementById('lc').value;
const l=document.getElementById('ll').value;
if(!n)return;
user={name:n,email:e,pass:p,country:c,lang:l};
localStorage.setItem('bris_user',JSON.stringify(user));
document.getElementById('uname').textContent=n.split(' ')[0];
document.getElementById('av').textContent=n[0].toUpperCase();
document.getElementById('loginModal').classList.remove('show');
fetch('/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid,name:n,email:e,country:c,lang:l})});}
function attachFile(inp){if(inp.files[0]){
fileName=inp.files[0].name;
const r=new FileReader();
r.onload=function(){fileData=r.result};
r.readAsArrayBuffer(inp.files[0]);
document.getElementById('q').placeholder='📎 '+fileName;}}
function bufToB64(buf){
let bin='';const bytes=new Uint8Array(buf);
for(let i=0;i<bytes.length;i+=8192){
bin+=String.fromCharCode.apply(null,bytes.subarray(i,i+8192));}
return btoa(bin);}
async function send(){
const q=document.getElementById('q').value.trim();
if(!q&&!fileData)return;
document.getElementById('q').value='';document.getElementById('q').style.height='auto';
document.getElementById('q').placeholder='Ask anything...';
document.getElementById('btn').disabled=true;
const chat=document.getElementById('chat');
let uh='<div class="txt">'+esc(q||'(file)')+'</div>';
if(fileName)uh='<div class="file-tag">📎 '+esc(fileName)+'</div>'+uh;
chat.innerHTML+='<div class="msg msg-user">'+uh+'</div>';
const id='t'+Date.now();
chat.innerHTML+='<div class="msg msg-ai" id="'+id+'"><div class="txt"><div class="typing"><span></span><span></span><span></span></div></div></div>';
chat.scrollTop=chat.scrollHeight;
if(!navigator.onLine){
document.getElementById(id).innerHTML='<div class="txt"><span class="error">⚠️ Offline. Check connection.</span></div>';
document.getElementById('btn').disabled=false;return;}
try{
const body={sid,q:q||'(analyze attached file)',tier};
if(fileData){body.file_b64=bufToB64(fileData);body.filename=fileName;fileData=null;fileName='';}
const ctrl=new AbortController();
const to=setTimeout(()=>ctrl.abort(),120000);
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal});
clearTimeout(to);
const d=await r.json();
document.getElementById(id).innerHTML='<div class="txt">'+fmt(d.reply)+'</div>';
}catch(e){
let m=e.name==='AbortError'?'Timed out. Try again.':(navigator.onLine?'Error: '+esc(e.message):'Offline. Check connection.');
document.getElementById(id).innerHTML='<div class="txt"><span class="error">⚠️ '+m+'</span></div>';
}
document.getElementById('btn').disabled=false;
chat.scrollTop=chat.scrollHeight;}
window.addEventListener('offline',()=>{document.getElementById('q').placeholder='⚠️ Offline'});
window.addEventListener('online',()=>{document.getElementById('q').placeholder='Ask anything...'});
</script></body></html>"""

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    sid = body.get("sid", "default")
    file_content = ""
    if body.get("file_b64"):
        try:
            raw = base64.b64decode(body["file_b64"])
            file_content = read_file(body.get("filename","file"), raw)
        except:
            file_content = "[File could not be decoded]"
    reply = bris_ai(sid, body["q"], tier=body.get("tier","free"), file_content=file_content)
    return {"reply": reply}

@app.post("/profile")
async def profile(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    if body.get("name"): s["name"] = body["name"]
    if body.get("email"): s["email"] = body["email"]
    if body.get("country"): s["country"] = body["country"]
    if body.get("lang"): s["lang"] = body["lang"]
    save_session(body.get("sid","default"), s)
    return {"ok": True}

@app.post("/memory")
async def memory(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    return {
        "name": s.get("name",""),
        "country": s.get("country",""),
        "lang": s.get("lang",""),
        "email": s.get("email",""),
        "count": len(s.get("messages",[]))
    }   
