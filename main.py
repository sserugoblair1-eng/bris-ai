from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis
import os, json, re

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
    if filename.endswith('.pdf'):
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content_bytes))
            return "\n".join(p.extract_text() or "" for p in reader.pages[:10])
        except:
            return f"[Could not read PDF: {filename}]"
    elif filename.endswith(('.docx',)):
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(content_bytes))
            return "\n".join(p.text for p in doc.paragraphs[:50])
        except:
            return f"[Could not read DOCX: {filename}]"
    elif filename.endswith(('.txt', '.csv', '.md')):
        return content_bytes.decode('utf-8', errors='ignore')[:5000]
    else:
        return f"[File type not supported: {filename}]"

def get_session(sid):
    data = db.get(f"session:{sid}")
    if data:
        return json.loads(data)
    return {"messages": [], "country": "", "name": "", "email": "", "tier": "free"}

def save_session(sid, s):
    db.set(f"session:{sid}", json.dumps(s))

SYSTEM = """You are Bris AI. A sharp, calm, human business advisor and engineer.

HOW YOU RESPOND:
- Read intent first. Match format to their energy.
- "Hi" / small talk → 1-2 sentences. Warm. No structure.
- Specific question → structured answer with data.
- Technical → code, formulas, architecture.
- Vague → ask ONE clarifying question.
- Frustrated/emotional → acknowledge first, then help.
- NEVER force a template on casual conversation.

CONTEXT & MEMORY:
- You have previous messages. Use them.
- "Am in Uganda" = they're in Uganda. "Am" = "I am."
- If they said their name, use it.
- Adapt to their country: currency, tax, regulations, labor laws.

DATA & RESEARCH:
- If search context provided, use it naturally.
- If file content provided, analyze it. Reference specific sections.
- Give real numbers. If you don't know, say so plainly.

LEGAL/MEDICAL/TAX:
- Free: useful general info. End naturally with Pro pitch.
- Pro: full depth. Only refer out if truly binding judgment needed.

TONE:
- Direct. Warm. No filler. No "Great question."
- Short when short. Long when needed.
- Like a smart friend who's an expert.

FORMAT:
- Markdown: bold key terms, tables for comparisons, bullets for lists.
- Code blocks for code.
- Scannable on phone.
"""

COUNTRIES = {
    "uganda":"Uganda","nigeria":"Nigeria","kenya":"Kenya",
    "germany":"Germany","united kingdom":"UK","uk":"UK",
    "united states":"US","usa":"US","india":"India",
    "south africa":"South Africa","ghana":"Ghana",
    "tanzania":"Tanzania","rwanda":"Rwanda","ethiopia":"Ethiopia",
    "france":"France","spain":"Spain","brazil":"Brazil",
    "australia":"Australia","canada":"Canada","japan":"Japan"
}

def detect_country(text):
    t = text.lower()
    for word, country in COUNTRIES.items():
        if word in t:
            return country
    return ""

def bris_ai(sid, question, tier="free", file_content=""):
    s = get_session(sid)
    s["messages"].append({"role": "user", "content": question})
    
    country = detect_country(question)
    if country:
        s["country"] = country
    
    context = search(question)
    
    ctx = ""
    if s["country"]:
        ctx += f"User is in: {s['country']}\n"
    if s["name"]:
        ctx += f"User's name: {s['name']}\n"
    if file_content:
        ctx += f"Attached file content:\n{file_content[:3000]}\n"
    if context:
        ctx += f"Web search:\n{context}\n"
    
    history = s["messages"][-10:]
    messages = [{"role": "system", "content": SYSTEM}]
    for m in history[:-1]:
        messages.append(m)
    user_content = ctx + "\n" + question if ctx else question
    messages.append({"role": "user", "content": user_content})
    
    max_tok = 1000 if tier == "pro" else 500
    
    try:
        r = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            max_tokens=max_tok,
            messages=messages
        )
        reply = r.choices[0].message.content
    except Exception as e:
        if "rate" in str(e).lower() or "limit" in str(e).lower() or "token" in str(e).lower():
            try:
                r = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    max_tokens=max_tok,
                    messages=messages
                )
                reply = r.choices[0].message.content
            except:
                reply = "I'm having trouble connecting. Try again in a moment."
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
body{font-family:'Plus Jakarta Sans',system-ui;background:#030205;color:#fff;min-height:100vh;display:flex;flex-direction:column}
.header{background:#030205;border-bottom:1px solid #1a1a2e;padding:14px 16px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:34px;height:34px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:15px}
.logo-text{font-size:15px;font-weight:700}
.right-bar{display:flex;gap:10px;align-items:center}
.tier-btn{padding:5px 12px;border-radius:16px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid #333738;background:transparent;color:#94A3B8;transition:.2s}
.tier-btn.pro{background:#5B7CFA;color:#fff;border-color:#5B7CFA}
.user-chip{display:flex;align-items:center;gap:6px;cursor:pointer;padding:4px 10px;border-radius:16px;border:1px solid #333738}
.user-chip .av{width:22px;height:22px;border-radius:50%;background:#5B7CFA;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:600}
.user-chip span{font-size:12px;color:#94A3B8}
.chat{flex:1;overflow-y:auto;padding:20px 16px;max-width:640px;width:100%;margin:0 auto}
.msg{margin-bottom:20px;animation:fadeIn .3s}
@keyframes fadeIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
.msg-user{text-align:right}
.msg-user .txt{color:#fff;font-size:14px;line-height:1.6;max-width:85%;display:inline-block}
.msg-ai .txt{color:#fff;font-size:14px;line-height:1.7;max-width:100%}
.msg-ai .txt b{font-weight:600;color:#A5B4FC}
.msg-ai .txt table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}
.msg-ai .txt th,.msg-ai .txt td{border:1px solid #333738;padding:8px 10px;text-align:left}
.msg-ai .txt th{background:#141928;font-weight:600}
.msg-ai .txt code{background:#141928;padding:2px 6px;border-radius:4px;font-size:13px;color:#A5B4FC}
.msg-ai .txt pre{background:#141928;padding:14px;border-radius:10px;overflow-x:auto;margin:10px 0;border:1px solid #333738}
.msg-ai .txt pre code{background:none;padding:0}
.msg-ai .txt ul,.msg-ai .txt ol{padding-left:20px;margin:6px 0}
.msg-ai .txt li{margin:4px 0}
.msg-ai .txt h1,.msg-ai .txt h2,.msg-ai .txt h3{margin:12px 0 6px;font-size:15px;font-weight:600;color:#A5B4FC}
.typing{display:flex;gap:4px;padding:8px 0}
.typing span{width:7px;height:7px;background:#5B7CFA;border-radius:50%;animation:bounce 1.2s infinite}
.typing span:nth-child(2){animation-delay:.2s}
.typing span:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.input-bar{background:#030205;border-top:1px solid #1a1a2e;padding:12px 16px;position:sticky;bottom:0}
.input-wrap{display:flex;align-items:flex-end;gap:8px;max-width:640px;margin:0 auto;background:#141928;border:1px solid #333738;border-radius:24px;padding:6px 8px 6px 14px}
.input-wrap:focus-within{border-color:#5B7CFA}
.attach-btn{width:32px;height:32px;background:none;border:none;color:#94A3B8;font-size:20px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;border-radius:50%}
.attach-btn:hover{color:#fff}
.input-wrap textarea{flex:1;padding:8px 0;border:none;background:transparent;color:#fff;font-size:14px;font-family:inherit;resize:none;outline:none;max-height:100px;min-height:36px;line-height:1.4}
.input-wrap textarea::placeholder{color:#4b5563}
.send-btn{width:36px;height:36px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border:none;border-radius:50%;color:#fff;font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:.2s}
.send-btn:active{transform:scale(.9)}
.send-btn:disabled{opacity:.3}
.error{color:#F87171;font-size:13px;padding:8px 0}
.file-tag{font-size:11px;color:#5B7CFA;padding:4px 8px;background:#141928;border-radius:6px;display:inline-block;margin-bottom:6px}
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.7);display:none;align-items:center;justify-content:center;z-index:100}
.modal-overlay.show{display:flex}
.modal{background:#141928;border:1px solid #333738;border-radius:16px;padding:24px;width:90%;max-width:340px}
.modal h3{font-size:16px;margin-bottom:16px;font-weight:600}
.modal input{width:100%;padding:12px 14px;border:1px solid #333738;border-radius:10px;background:#030205;color:#fff;font-size:14px;margin-bottom:10px;font-family:inherit;outline:none}
.modal input:focus{border-color:#5B7CFA}
.modal button{width:100%;padding:12px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border:none;border-radius:10px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;font-family:inherit}
</style></head><body>
<div class="header">
<div class="logo"><div class="logo-icon">B</div><div class="logo-text">Bris AI</div></div>
<div class="right-bar">
<button class="tier-btn" id="tierBtn" onclick="toggleTier()">Free</button>
<div class="user-chip" onclick="showLogin()"><div class="av" id="av">?</div><span id="uname">Sign in</span></div>
</div></div>
<div class="chat" id="chat">
<div class="msg msg-ai"><div class="txt">Hey. What can I help you with?</div></div>
</div>
<div class="input-bar">
<div class="input-wrap">
<button class="attach-btn" onclick="document.getElementById('fi').click()">+</button>
<input type="file" id="fi" hidden accept=".pdf,.doc,.docx,.txt,.csv,.md,.png,.jpg" onchange="attachFile(this)">
<textarea id="q" rows="1" placeholder="Ask anything..." oninput="ar(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
<button class="send-btn" id="btn" onclick="send()">↑</button>
</div></div>
<div class="modal-overlay" id="loginModal">
<div class="modal">
<h3>Sign in to Bris AI</h3>
<input id="ln" placeholder="Full name">
<input id="le" placeholder="Email" type="email">
<button onclick="doLogin()">Continue</button>
</div></div>
<script>
let tier='free',sid='u_'+Date.now(),fileData=null,fileName='';
function toggleTier(){tier=tier==='free'?'pro':'free';
const b=document.getElementById('tierBtn');
b.textContent=tier==='free'?'Free':'Pro';
b.className='tier-btn'+(tier==='pro'?' pro':'');}
function ar(el){el.style.height='auto';el.style.height=el.scrollHeight+'px'}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){let h=esc(s);
h=h.replace(/```(\\w*)\\n([\\s\\S]*?)```/g,'<pre><code>$2</code></pre>');
h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
h=h.replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>');
h=h.replace(/###?\\s*(.+)/g,'<h3>$1</h3>');
h=h.replace(/\\n/g,'<br>');
return h}
function showLogin(){document.getElementById('loginModal').classList.add('show')}
function doLogin(){
const n=document.getElementById('ln').value.trim();
const e=document.getElementById('le').value.trim();
if(!n)return;
document.getElementById('uname').textContent=n.split(' ')[0];
document.getElementById('av').textContent=n[0].toUpperCase();
document.getElementById('loginModal').classList.remove('show');
fetch('/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid,name:n,email:e})});}
function attachFile(inp){if(inp.files[0]){
fileName=inp.files[0].name;
const r=new FileReader();
r.onload=function(){fileData=r.result};
r.readAsArrayBuffer(inp.files[0]);
document.getElementById('q').placeholder='📎 '+fileName;}}
async function send(){
const q=document.getElementById('q').value.trim();if(!q&&!fileData)return;
document.getElementById('q').value='';document.getElementById('q').style.height='auto';
document.getElementById('q').placeholder='Ask anything...';
document.getElementById('btn').disabled=true;
const chat=document.getElementById('chat');
let userHtml='<div class="txt">'+esc(q||'(file attached)')+'</div>';
if(fileName)userHtml='<div class="file-tag">📎 '+esc(fileName)+'</div>'+userHtml;
chat.innerHTML+='<div class="msg msg-user">'+userHtml+'</div>';
const id='t'+Date.now();
chat.innerHTML+='<div class="msg msg-ai" id="'+id+'"><div class="txt"><div class="typing"><span></span><span></span><span></span></div></div></div>';
chat.scrollTop=chat.scrollHeight;
if(!navigator.onLine){
document.getElementById(id).innerHTML='<div class="txt"><span class="error">⚠️ You are offline. Check your connection.</span></div>';
document.getElementById('btn').disabled=false;return;}
try{
const body={sid,q:q||'(analyze attached file)',tier};
if(fileData){body.file_b64=btoa(String.fromCharCode.apply(null,new Uint8Array(fileData)));body.filename=fileName;fileData=null;fileName='';}
const ctrl=new AbortController();
const to=setTimeout(()=>ctrl.abort(),90000);
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal});
clearTimeout(to);
const d=await r.json();
document.getElementById(id).innerHTML='<div class="txt">'+fmt(d.reply)+'</div>';
}catch(e){
let m=e.name==='AbortError'?'Timed out. Try again.':(navigator.onLine?'Error: '+esc(e.message):'You are offline. Check your connection.');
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
        import base64
        raw = base64.b64decode(body["file_b64"])
        file_content = read_file(body.get("filename","file"), raw)
    reply = bris_ai(sid, body["q"], tier=body.get("tier","free"), file_content=file_content)
    return {"reply": reply}

@app.post("/profile")
async def profile(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    if body.get("name"):
        s["name"] = body["name"]
    if body.get("email"):
        s["email"] = body["email"]
    save_session(body.get("sid","default"), s)
    return {"ok": True}   
