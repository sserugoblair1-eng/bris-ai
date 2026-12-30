from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from ddgs import DDGS
import os

client = Groq(api_key=os.environ["GROQ_API_KEY"])

def search(query, max_results=3):
    try:
        results = DDGS().text(query, max_results=max_results, timeout=8)
        return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    except:
        return "No external data."

SYSTEM_FREE = """You are Bris AI, a professional business advisor, technical engineer, and operations manager.
GEOGRAPHY: Auto-detect country. Adapt regulations, currency, tax.
RULES: Answer -> Data -> Caveat -> Next step. Confidence tag. No filler. Max 300 words.
LEGAL/MEDICAL/TAX: General info only. End with upgrade pitch to Pro ($29/mo)."""

SYSTEM_PRO = """You are Bris AI, a premium business advisor, technical engineer, and operations manager.
GEOGRAPHY: Auto-detect country. Adapt all answers.
RULES: Answer -> Data -> Caveat -> Next step. Confidence tag. Tables. Max 800 words.
LEGAL/MEDICAL/TAX: Full analysis. Push to solve. Only refer with SPECIFIC professional + why."""

def bris_ai(question, tier="free", country=""):
    context = search(question)
    user_msg = f"Context:\n{context}\n\n"
    if country:
        user_msg += f"User is in: {country}\n"
    user_msg += f"Question: {question}"
    system = SYSTEM_PRO if tier == "pro" else SYSTEM_FREE
    try:
        r = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            max_tokens=500,
            messages=[{"role":"system","content":system},{"role":"user","content":user_msg}]
        )
        return r.choices[0].message.content
    except Exception as e:
        if "rate" in str(e).lower() or "limit" in str(e).lower():
            r = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                max_tokens=500,
                messages=[{"role":"system","content":system},{"role":"user","content":user_msg}]
            )
            return r.choices[0].message.content
        return f"Error: {str(e)[:200]}"

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bris AI</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter',system-ui;background:#f8f9fb;color:#1a1a2e;min-height:100vh;display:flex;flex-direction:column}
.header{background:#fff;border-bottom:1px solid #e8ecf1;padding:16px 20px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:10}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:32px;height:32px;background:linear-gradient(135deg,#4f46e5,#7c3aed);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:700;font-size:14px}
.logo-text{font-size:16px;font-weight:700;color:#1a1a2e}
.logo-sub{font-size:11px;color:#6b7280;font-weight:400}
.tier-btn{padding:6px 14px;border-radius:20px;font-size:12px;font-weight:600;cursor:pointer;border:1px solid #e8ecf1;background:#fff;color:#6b7280;transition:.2s}
.tier-btn.pro{background:#4f46e5;color:#fff;border-color:#4f46e5}
.chat{flex:1;overflow-y:auto;padding:20px 16px;max-width:680px;width:100%;margin:0 auto}
.msg{margin-bottom:16px;animation:fadeIn .3s}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.msg-user{display:flex;justify-content:flex-end}
.msg-ai{display:flex;justify-content:flex-start}
.bubble{max-width:85%;padding:12px 16px;border-radius:16px;font-size:14px;line-height:1.6}
.msg-user .bubble{background:#4f46e5;color:#fff;border-bottom-right-radius:4px}
.msg-ai .bubble{background:#fff;border:1px solid #e8ecf1;border-bottom-left-radius:4px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
.bubble b{font-weight:600}
.bubble table{width:100%;border-collapse:collapse;margin:8px 0;font-size:13px}
.bubble th,.bubble td{border:1px solid #e8ecf1;padding:6px 8px;text-align:left}
.bubble th{background:#f8f9fb;font-weight:600}
.typing{display:flex;gap:4px;padding:12px 16px}
.typing span{width:8px;height:8px;background:#c7d2fe;border-radius:50%;animation:bounce 1.2s infinite}
.typing span:nth-child(2){animation-delay:.2s}
.typing span:nth-child(3){animation-delay:.4s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-6px)}}
.input-bar{background:#fff;border-top:1px solid #e8ecf1;padding:12px 16px;position:sticky;bottom:0}
.input-row{display:flex;gap:8px;max-width:680px;margin:0 auto}
.input-row input{flex:1;padding:12px 16px;border:1px solid #e8ecf1;border-radius:12px;font-size:14px;font-family:inherit;outline:none;transition:.2s}
.input-row input:focus{border-color:#4f46e5;box-shadow:0 0 0 3px rgba(79,70,229,.1)}
.input-row button{padding:12px 20px;background:#4f46e5;color:#fff;border:none;border-radius:12px;font-size:14px;font-weight:600;cursor:pointer;transition:.2s;font-family:inherit}
.input-row button:active{transform:scale(.96)}
.input-row button:disabled{opacity:.5}
.error{color:#dc2626;font-size:13px;padding:8px 0}
</style></head><body>
<div class="header">
<div class="logo"><div class="logo-icon">B</div>
<div><div class="logo-text">Bris AI</div><div class="logo-sub">Business · Engineering · Research</div></div></div>
<button class="tier-btn" id="tierBtn" onclick="toggleTier()">Free</button>
</div>
<div class="chat" id="chat">
<div class="msg msg-ai"><div class="bubble">What do you need help with today?</div></div>
</div>
<div class="input-bar"><div class="input-row">
<input id="q" placeholder="Ask anything..." onkeydown="if(event.key==='Enter')send()">
<button id="btn" onclick="send()">Send</button>
</div></div>
<script>
let tier='free';
function toggleTier(){tier=tier==='free'?'pro':'free';
const b=document.getElementById('tierBtn');
b.textContent=tier==='free'?'Free':'Pro $29/mo';
b.className='tier-btn'+(tier==='pro'?' pro':'');}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){return esc(s).replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>').replace(/\\n/g,'<br>').replace(/\\|(.+?)\\|/g,m=>{const c=m.split('|').filter(x=>x.trim());return c.map(x=>'<td>'+x.trim()+'</td>').join('')})}
async function send(){
const q=document.getElementById('q').value.trim();if(!q)return;
document.getElementById('q').value='';
document.getElementById('btn').disabled=true;
const chat=document.getElementById('chat');
chat.innerHTML+='<div class="msg msg-user"><div class="bubble">'+esc(q)+'</div></div>';
const id='t'+Date.now();
chat.innerHTML+='<div class="msg msg-ai" id="'+id+'"><div class="bubble typing"><span></span><span></span><span></span></div></div>';
chat.scrollTop=chat.scrollHeight;
try{
const ctrl=new AbortController();
const to=setTimeout(()=>ctrl.abort(),60000);
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q,tier}),signal:ctrl.signal});
clearTimeout(to);
const d=await r.json();
document.getElementById(id).innerHTML='<div class="bubble">'+fmt(d.reply)+'</div>';
}catch(e){
document.getElementById(id).innerHTML='<div class="bubble"><div class="error">⚠️ '+(e.name==='AbortError'?'Request timed out (60s). Try again.':'Error: '+esc(e.message))+'</div></div>';
}
document.getElementById('btn').disabled=false;
chat.scrollTop=chat.scrollHeight;}
</script></body></html>"""

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    reply = bris_ai(body["q"], tier=body.get("tier","free"), country=body.get("country",""))
    return {"reply": reply}   
