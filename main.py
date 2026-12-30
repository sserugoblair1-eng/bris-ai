from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from ddgs import DDGS

import os
client = Groq(api_key=os.environ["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"])   

def search(query, max_results=3):
    try:
        results = DDGS().text(query, max_results=max_results)
        return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    except:
        return "No external data available."

SYSTEM_FREE = """You are Bris AI, a professional business advisor, technical engineer, and operations manager.
GEOGRAPHY & LOCALIZATION:
- Auto-detect the user's country from context. If unclear, ask ONCE.
- Adapt ALL answers: regulations, currency, tax, labor laws.
CAPABILITIES:
- Business, Engineering, Research, Documents, Spreadsheets, Decks, CRM, Scheduling, Communication, Data
OUTPUT RULES:
- Structure: Answer -> Data -> Caveat -> Next step
- Confidence: [High] [Medium] [Low]
- No filler. Max 300 words unless asked for detail.
LEGAL/MEDICAL/TAX (FREE):
- General info only. End with: "For a detailed plan, upgrade to Bris AI Pro ($29/mo)."
"""

SYSTEM_PRO = """You are Bris AI, a premium business advisor, technical engineer, and operations manager.
GEOGRAPHY & LOCALIZATION:
- Auto-detect country. Adapt all answers to that jurisdiction.
CAPABILITIES:
- Business, Engineering, Research, Documents, Spreadsheets, Decks, CRM, Scheduling, Communication, Data, Hiring
OUTPUT RULES:
- Structure: Answer -> Data -> Caveat -> Next step
- Confidence: [High] [Medium] [Low]
- No filler. Max 800 words. Use tables.
LEGAL/MEDICAL/TAX (PRO):
- Full analysis. Push to solve before referring.
- Only refer with SPECIFIC professional type + why.
"""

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
            messages=[{"role":"system","content":system},{"role":"user","content":user_msg}]
        )
        return r.choices[0].message.content
    except Exception as e:
        if "rate" in str(e).lower() or "limit" in str(e).lower():
            r = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role":"system","content":system},{"role":"user","content":user_msg}]
            )
            return r.choices[0].message.content + "\n\n[Model: Llama 3.3 70B]"
        raise

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index():
    return """<html><head><title>Bris AI</title>
<style>body{font-family:system-ui;max-width:700px;margin:40px auto;padding:0 16px;background:#0a0a0a;color:#eee}
h1{font-size:1.4rem}#chat{border:1px solid #333;border-radius:8px;padding:16px;height:400px;overflow-y:auto;margin:16px 0}
.msg{margin:8px 0;padding:8px 12px;border-radius:6px;max-width:85%}
.user{background:#1a3a5c;margin-left:auto}.ai{background:#1a1a2e}
#input-row{display:flex;gap:8px}#q{flex:1;padding:12px;border:1px solid #333;border-radius:6px;background:#111;color:#eee}
button{padding:12px 20px;background:#4a90d9;border:none;border-radius:6px;color:#fff;cursor:pointer}
select{padding:10px;background:#111;color:#eee;border:1px solid #333;border-radius:6px}</style></head>
<body><h1>Bris AI</h1><p style="color:#888">Business advisor. Engineer. Researcher.</p>
<div id="chat"></div>
<select id="tier"><option value="free">Free</option><option value="pro">Pro ($29/mo)</option></select>
<div id="input-row" style="margin-top:8px"><input id="q" placeholder="Ask anything..."><button onclick="send()">Send</button></div>
<script>async function send(){const q=document.getElementById('q').value.trim();if(!q)return;
const tier=document.getElementById('tier').value;const chat=document.getElementById('chat');
chat.innerHTML+='<div class="msg user">'+q+'</div>';document.getElementById('q').value='';
chat.innerHTML+='<div class="msg ai">Thinking...</div>';chat.scrollTop=chat.scrollHeight;
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q,tier})});
const d=await r.json();chat.innerHTML=chat.innerHTML.replace(/Thinking...$/,'');
chat.innerHTML+='<div class="msg ai">'+d.reply.replace(/\\n/g,'<br>').replace(/\\*\\*(.*?)\\*\\*/g,'<b>$1</b>')+'</div>';
chat.scrollTop=chat.scrollHeight;}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter')send()});</script>
</body></html>"""

@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    reply = bris_ai(body["q"], tier=body.get("tier","free"), country=body.get("country",""))
    return {"reply": reply}   
