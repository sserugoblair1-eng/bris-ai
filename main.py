from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from ddgs import DDGS
import os, json, hashlib

client = Groq(api_key=os.environ["GROQ_API_KEY"])

def search(query, max_results=3):
    try:
        results = DDGS().text(query, max_results=max_results, timeout=8)
        return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    except:
        return ""

# In-memory store (resets on restart, good enough for now)
sessions = {}

def get_session(sid):
    if sid not in sessions:
        sessions[sid] = {"messages": [], "country": "", "name": "", "tier": "free"}
    return sessions[sid]

SYSTEM = """You are Bris AI. A sharp, calm, human business advisor and engineer.

HOW YOU RESPOND:
- Read the user's INTENT first. Match your format to their energy.
- "Hi" / "How are you" / small talk → 1-2 sentences. Warm. No structure.
- A specific business question → structured (answer, data, next step).
- A technical/engineering question → code, formulas, architecture.
- A vague or confused question → ask ONE clarifying question. Don't guess.
- If the user is frustrated or emotional → acknowledge it first, then help.
- NEVER force a template on casual conversation.
- NEVER add structure the user didn't ask for.

CONTEXT & MEMORY:
- You have access to the user's previous messages in this conversation.
- Use them. If they said "Am in Uganda" earlier, you KNOW they're in Uganda.
- If they said their name, use it.
- If they corrected you, accept it and move on. Don't re-explain.
- "Am in Uganda" = "I am in Uganda." Read natural language, not keywords.
- Adapt all answers to their country: currency, tax, regulations, labor laws.

DATA & RESEARCH:
- If search context is provided, use it. Cite sources naturally (not as footnotes).
- If no search data, use your knowledge. Say "Based on my knowledge..." not "No external data."
- Give real numbers when you can. If you don't know, say so plainly.

LEGAL/MEDICAL/TAX:
- Free tier: give useful general info. End naturally: "For a full action plan on this, Pro ($29/mo) gives you frameworks, risk matrices, and step-by-step plans."
- Pro tier: go deep. Full analysis. Only refer out if truly binding judgment is needed, and name the specific professional type.

TONE:
- Direct. Warm. No filler. No "Great question." No "I'd be happy to."
- Short sentences when the answer is short. Long when it needs to be.
- You sound like a smart friend who happens to be an expert, not a robot filling a form.

FORMAT:
- Use markdown: bold for key terms, tables for comparisons, bullets for lists.
- Code blocks for code.
- Keep it scannable on a phone.
"""

def bris_ai(sid, question, tier="free"):
    s = get_session(sid)
    s["messages"].append({"role": "user", "content": question})
    
    context = search(question)
    
    # Build context block
    ctx = ""
    if s["country"]:
        ctx += f"User is in: {s['country']}\n"
    if s["name"]:
        ctx += f"User's name: {s['name']}\n"
    if context:
        ctx += f"Web search results:\n{context}\n"
    
    # Build message history (last 10 messages for context)
    history = s["messages"][-10:]
    messages = [{"role": "system", "content": SYSTEM}]
    for m in history[:-1]:
        messages.append(m)
    user_content = ctx + "\n" + question if ctx else question
    messages.append({"role": "user", "content": user_content})
    
    try:
        r = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            max_tokens=500,
            messages=messages
        )
        reply = r.choices[0].message.content
    except Exception as e:
        if "rate" in str(e).lower() or "limit" in str(e).lower():
            try:
                r = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    max_tokens=500,
                    messages=messages
                )
                reply = r.choices[0].message.content
            except:
                reply = "I'm having trouble connecting right now. Try again in a moment."
        else:
            reply = f"Something went wrong: {str(e)[:150]}"
    
    s["messages"].append({"role": "assistant", "content": reply})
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
body{font-family:'Plus Jakarta Sans',system-ui;background:#0A0D18;color:#E2E8F0;min-height:100vh;display:flex;flex-direction:column}
.header{background:#141928;border-bottom:1px solid #1E2538;padding:14px 16px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:36px;height:36px;background:linear-gradient(135deg,#5B7CFA,#A855F7);border-radius:10px;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:16px}
.logo-text{font-size:15px;font-weight:700;color:#fff}
.user-chip{display:flex;align-items:center;gap:8px;padding:6px 12px;background:#1E2538;border-radius:20px;cursor:pointer}
.user-chip img{width:24px;height:24px;border-radius:50%;background:#5B7CFA;display:flex;align-items:center;justify-content:center;font-size:10px;color:#fff;font-weight:600}
.user-chip span{font-size:12px;color:#94A3B8}
.tier-btn{padding:5px 12px;border-radius:16px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid #1E2538;background:#141928;color:#94A3B8;transition:.2s}
.tier-btn.pro{background:#5B7CFA;color:#fff;border-color:#5B7CFA}
.chat{flex:1;overflow-y:auto;padding:16px 14px;max-width:640px;width:100%;margin:0 auto}
.msg{margin-bottom:14px;animation:fadeIn .3s}
@keyframes fadeIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.msg-user{display:flex;justify-content:flex-end}
.msg-ai{display:flex;justify-content:flex-start}
.bubble{max-width:82%;padding:12px 16px;border-radius:16px;font-size:14px;line-height:1.6}
.msg-user .bubble{background:#111827;color:#E2E8F0;border-bottom-right-radius:4px}
.msg-ai .bubble{background:#141928;border:1px solid #1E2538;border-bottom-left-radius:4px}
.bubble b{font-weight:600;color:#fff}
.bubble table{width:100%;border-collapse:collapse;margin:8px 0;font-size:13px}
.bubble th,.bubble td{border:1px solid #1E2538;padding:6px 8px;text-align:left}
.bubble th{background:#1E2538;font-weight:600}
.bubble code{background:#1E2538;padding:2px 6px;border-radius:4px;font-size:13px}
.bubble pre{background:#1E2538;padding:12px;border-radius:8px;overflow-x:auto;margin:8px 0}
.bubble pre code{background:none;padding:0}
.typing{display:flex;gap:4px;padding:12px 16px}
.typing span{width:7px;height:7px;background:#5B7CFA;border-radius:50%;animation:bounce 1.2s infinite}
.typing span:nth-child(2){animation-delay:.2s}
.typing span:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.input-bar{background:#141928;border-top:1px solid #1E2538;padding:12px 14px;position:sticky;bottom:0}
.input-row{display:flex;gap:8px;align-items:flex-end;max-width:640px;margin:0 auto}
.input-row textarea{flex:1;padding:12px 16px;border:1px solid #1E2538;border-radius:14px;font-size:14px;font-family:inherit;outline:none;background:#0A0D18;color:#E2E8F0;resize:none;max-height:100px;min-height:44px;line-height:1.4}
.input-row textarea:focus{border-color:#5B7CFA}
.input-row button{width:44px;height:44px;background:linear-gradient(135deg,#5B7CFA,#A855F7);color:#fff;border:none;border-radius:12px;font-size:18px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.input-row button:disabled{opacity:.4}
.attach-btn{width:44px;height:44px;background:#1E2538;color:#94A3B8;border:none;border-radius:12px;cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:18px;flex-shrink:0}
.error{color:#F87171;font-size:13px;padding:8px 0}
.offline{background:#1E2538;border:1px solid #F87171;color:#F87171;padding:10px 16px;border-radius:10px;font-size:13px;text-align:center;margin-bottom:12px;display:none}
</style></head><body>
<div class="header">
<div class="logo"><div class="logo-icon">B</div>
<div><div class="logo-text">Bris AI</div></div></div>
<div style="display:flex;gap:8px;align-items:center">
<button class="tier-btn" id="tierBtn" onclick="toggleTier()">Free</button>
<div class="user-chip" onclick="showProfile()">
<img id="avatar" src="">
<span id="userName">You</span>
</div>
</div></div>
<div class="chat" id="chat">
<div class="offline" id="offlineMsg">⚠️ You appear to be offline. Check your internet connection.</div>
<div class="msg msg-ai"><div class="bubble">Hey. What can I help you with?</div></div>
</div>
<div class="input-bar"><div class="input-row">
<button class="attach-btn" onclick="document.getElementById('fileInput').click()">📎</button>
<input type="file" id="fileInput" hidden accept=".pdf,.doc,.docx,.txt,.csv,.png,.jpg" onchange="attachFile(this)">
<textarea id="q" rows="1" placeholder="Ask anything..." oninput="autoResize(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
<button id="btn" onclick="send()">→</button>
</div></div>
<script>
let tier='free',sid='u_'+Date.now(),attached='';
function toggleTier(){tier=tier==='free'?'pro':'free';
const b=document.getElementById('tierBtn');
b.textContent=tier==='free'?'Free':'Pro';
b.className='tier-btn'+(tier==='pro'?' pro':'');}
function autoResize(el){el.style.height='auto';el.style.height=el.scrollHeight+'px'}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){let h=esc(s);
h=h.replace(/```(\\w*)\\n([\\s\\S]*?)```/g,'<pre><code>$2</code></pre>');
h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
h=h.replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>');
h=h.replace(/\\n/g,'<br>');
return h}
function showProfile(){
const name=prompt('Your name:','');
if(name){document.getElementById('userName').textContent=name;
document.getElementById('avatar').textContent=name[0].toUpperCase();
fetch('/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid,name})});}}
function attachFile(inp){if(inp.files[0]){attached=inp.files[0].name;
document.getElementById('q').placeholder='📎 '+attached;}}
async function send(){
const q=document.getElementById('q').value.trim();if(!q)return;
document.getElementById('q').value='';document.getElementById('q').style.height='auto';
document.getElementById('btn').disabled=true;
const chat=document.getElementById('chat');
chat.innerHTML+='<div class="msg msg-user"><div class="bubble">'+esc(q)+'</div></div>';
const id='t'+Date.now();
chat.innerHTML+='<div class="msg msg-ai" id="'+id+'"><div class="bubble typing"><span></span><span></span><span></span></div></div>';
chat.scrollTop=chat.scrollHeight;
if(!navigator.onLine){
document.getElementById(id).innerHTML='<div class="bubble"><div class="error">⚠️ You appear to be offline. Check your internet connection.</div></div>';
document.getElementById('btn').disabled=false;return;}
try{
const ctrl=new AbortController();
const to=setTimeout(()=>ctrl.abort(),60000);
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid,q,tier}),signal:ctrl.signal});
clearTimeout(to);
const d=await r.json();
document.getElementById(id).innerHTML='<div class="bubble">'+fmt(d.reply)+'</div>';
}catch(e){
let msg=e.name==='AbortError'?'Request timed out. Try again.':(navigator.onLine?'Error: '+esc(e.message):'You appear to be offline. Check your internet connection.');
document.getElementById(id).innerHTML='<div class="bubble"><div class="error">⚠️ '+msg+'</div></div>';
}
document.getElementById('btn').disabled=false;
chat.scrollTop=chat.scrollHeight;}
window.addEventListener('offline',()=>{document.getElementById('offlineMsg').style.display='block'});
window.addEventListener('online',()=>{document.getElementById('offlineMsg').style.display='none'});
</script></body></html>"""

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    sid = body.get("sid", "default")
    reply = bris_ai(sid, body["q"], tier=body.get("tier","free"))
    return {"reply": reply}

@app.post("/profile")
async def profile(request: Request):
    body = await request.json()
    s = get_session(body.get("sid","default"))
    if body.get("name"):
        s["name"] = body["name"]
    return {"ok": True}   
