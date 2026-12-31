import sys,os,json,base64,re,datetime
print("Bris AI starting...",flush=True)
from fastapi import FastAPI,Request
from fastapi.responses import HTMLResponse,StreamingResponse
from groq import Groq
from ddgs import DDGS
from upstash_redis import Redis
from io import BytesIO

client=Groq(api_key=os.environ["GROQ_API_KEY"])
db=Redis(url=os.environ["UPSTASH_REDIS_REST_URL"],token=os.environ["UPSTASH_REDIS_REST_TOKEN"])
PRIMARY="qwen/qwen3.8-27b"
FALLBACK=["llama-3.3-70b-versatile","openai/gpt-oss-120b"]
TODAY=datetime.date.today().strftime("%B %d, %Y")

def search(q,n=4):
    try:
        r=DDGS().text(q,max_results=n,timeout=10)
        if not r:return""
        return"\n".join(f"{i}. {x.get('title','')} - {x.get('body','')[:250]}" for i,x in enumerate(r,1))
    except:return""

def clean_output(t):
    t=re.sub(r'^[-=+]{3,}\s*$','',t,flags=re.M)
    t=re.sub(r'\n{3,}','\n\n',t)
    t=t.strip()
    return t

def read_file(fn,raw):
    n=fn.lower()
    try:
        if n.endswith(".pdf"):
            from pypdf import PdfReader;import io
            rd=PdfReader(io.BytesIO(raw))
            return"\n".join(f"P{i+1}: {p.extract_text() or ''}" for i,p in enumerate(rd.pages[:20]))[:12000]
        elif n.endswith(".docx"):
            from docx import Document;import io
            d=Document(io.BytesIO(raw))
            return"\n".join(p.text for p in d.paragraphs[:120] if p.text.strip())[:10000]
        elif n.endswith((".txt",".csv",".md",".json")):
            return raw.decode("utf-8",errors="ignore")[:10000]
        return f"[File: {fn}]"
    except:return""

def get_s(sid):
    d=db.get(f"session:{sid}")
    return json.loads(d) if d else{"messages":[],"country":"","name":"","email":"","lang":"","project":""}

def save_s(sid,s):
    if len(s["messages"])>50:s["messages"]=s["messages"][-50:]
    db.set(f"session:{sid}",json.dumps(s))

def get_mem(sid,pool="shared"):
    d=db.get(f"mem:{sid}:{pool}")
    return json.loads(d) if d else[]

def save_mem(sid,pool,entries):
    db.set(f"mem:{sid}:{pool}",json.dumps(entries))

BLOCKED=["government_id","criminal_record","passport","ssn","national_id"]
SENSITIVE=["religion","politics","political_view","sexuality"]

def extract_facts(sid,question,reply):
    try:
        r=client.chat.completions.create(
            model="llama-3.3-70b-versatile",max_tokens=200,temperature=0,
            messages=[{"role":"system","content":f'Current date: {TODAY}. Extract 0-3 salient facts from this exchange. Return JSON array of {{"fact":"...","cat":"...","w":1-5}}. Categories: role,preference,project,location,format,other. BLOCKED (never extract): government IDs, criminal records, passport numbers, SSN. SENSITIVE (only if user explicitly asks to remember): religion, political views. If nothing worth storing, return [].'},
            {"role":"user","content":f"Q: {question[:500]}\nA: {reply[:500]}"}])
        txt=r.choices[0].message.content.strip()
        if txt.startswith("["):
            facts=json.loads(txt)
            safe=[]
            for f in facts:
                cat=f.get("cat","other").lower()
                if cat in BLOCKED:continue
                if cat in SENSITIVE:continue
                safe.append({"fact":f.get("fact",""),"cat":cat,"w":f.get("w",3),"ts":TODAY})
            if safe:
                pool=f"proj:{get_s(sid).get('project','general')}" if get_s(sid).get("project") else"shared"
                cur=get_mem(sid,pool)
                for sf in safe:
                    if not any(sf["fact"].lower() in e["fact"].lower() for e in cur):
                        cur.append(sf)
                save_mem(sid,pool,cur[-30:])
    except:pass

COUNTRIES={"uganda":"Uganda","nigeria":"Nigeria","kenya":"Kenya","germany":"Germany","united kingdom":"UK","uk":"UK","united states":"US","usa":"US","india":"India","south africa":"South Africa","ghana":"Ghana","tanzania":"Tanzania","rwanda":"Rwanda","ethiopia":"Ethiopia","france":"France","spain":"Spain","brazil":"Brazil","australia":"Australia","canada":"Canada","japan":"Japan","china":"China","turkey":"Turkey","uae":"UAE"}

def det_country(t):
    t=t.lower()
    for w,c in COUNTRIES.items():
        if re.search(rf"\b{re.escape(w)}\b",t):return c
    return""

def build_system(s):
    mem=get_mem(s.get("sid",""))
    mem_txt=""
    if mem:
        mem_txt="\n".join(f"- {e['fact']} ({e['cat']}, w{e['w']})" for e in mem[:10])
    return f"""Current date: {TODAY}
You are Bris AI. Concise. High-precision. Human.

USER CONTEXT:
- Name: {s.get('name','Unknown')}
- Country: {s.get('country','Unknown')}
- Language: {s.get('lang','English')}
- Project: {s.get('project','General')}
- Remembered facts:
{mem_txt if mem_txt else '(none yet)'}

RULES:
- Match user energy. "Hi"=one-liner. Complex=full depth.
- Never force templates. No "Answer -> Data -> Caveat" labels.
- Vague question=ask ONE clarifying question.
- Use conversation history. Never re-ask.
- "Am in Uganda"=they're in Uganda. "Am"="I am."
- Adapt currency, tax, regulations to their country.
- Weave search results naturally. Real numbers. If uncertain say "roughly".
- Bold key numbers. Tables for comparisons. Bullets for lists. Code blocks for code.
- For Excel: exact headers, formulas, sample rows. Verify column letters.
- For CRM: pipeline stages, fields, automations.
- For documents: full text ready to use.
- When generating a downloadable file, end with: "Download: filename.ext" on its own line.
- NEVER tell user to "copy-paste into Notepad/Word" unless explicitly asked.
- No filler. No "Great question." No "As an AI..."
- If an image is attached, analyze it directly. Never mention "file upload mechanics."
- Free tier: solid general info, mention Pro naturally. Pro: full depth.
- Legal/medical/tax: Free=general info. Pro=full analysis, only refer out for binding judgment.
"""

def build_msgs(s,q,tier,fc="",img_b64=""):
    ctx=""
    if fc:ctx+=f"Attached file content:\n{fc[:5000]}\n\n"
    sr=search(q) if len(q.split())>3 else""
    if sr:ctx+=f"Web search:\n{sr}\n\n"
    hist=s["messages"][-16:]
    msgs=[{"role":"system","content":build_system(s)}]
    for m in hist[:-1]:msgs.append(m)
    if img_b64:
        uc=[{"type":"text","text":(ctx+f"Question: {q}") if ctx else q},
            {"type":"image_url","image_url":{"url":f"data:image/jpeg;base64,{img_b64}"}}]
    else:
        uc=(ctx+f"Question: {q}") if ctx else q
    msgs.append({"role":"user","content":uc})
    return msgs

def stream_reply(sid,q,tier,fc="",img_b64=""):
    s=get_s(sid)
    s["messages"].append({"role":"user","content":q})
    c=det_country(q)
    if c:s["country"]=c
    msgs=build_msgs(s,q,tier,fc,img_b64)
    mt=8192 if tier=="pro" else 4096
    full=""
    for model in[PRIMARY]+[x for x in FALLBACK if x!=PRIMARY]:
        try:
            stream=client.chat.completions.create(model=model,max_tokens=mt,temperature=0.55,messages=msgs,stream=True)
            for chunk in stream:
                delta=chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full+=delta
                    yield f"data:{json.dumps({'t':delta})}\n\n"
            break
        except:
            full=""
            continue
    if not full:
        full="Connection issue. Try again."
        yield f"data:{json.dumps({'t':full})}\n\n"
    yield "data:[DONE]\n\n"
    s["messages"].append({"role":"assistant","content":full})
    save_s(sid,s)
    extract_facts(sid,q,full)

app=FastAPI()
print("App ready.",flush=True)

@app.get("/",response_class=HTMLResponse)
def index():return HTML

@app.post("/ask")
async def ask(request:Request):
    b=await request.json()
    sid=b.get("sid","default");fc="";img=""
    if b.get("file_b64"):
        try:
            raw=base64.b64decode(b["file_b64"])
            fn=b.get("filename","file")
            if fn.lower().endswith((".png",".jpg",".jpeg",".webp")):
                img=b["file_b64"]
            else:
                fc=read_file(fn,raw)
        except:fc="[decode error]"
    return StreamingResponse(stream_reply(sid,b.get("q",""),b.get("tier","free"),fc,img),media_type="text/event-stream")

@app.post("/profile")
async def profile(request:Request):
    b=await request.json();s=get_s(b.get("sid","default"))
    for k in["name","email","country","lang","project"]:
        if b.get(k):s[k]=b[k]
    save_s(b.get("sid","default"),s)
    return{"ok":True}

@app.post("/memory")
async def memory(request:Request):
    b=await request.json();sid=b.get("sid","default")
    return{"shared":get_mem(sid,"shared"),"project":get_mem(sid,f"proj:{get_s(sid).get('project','general')}"),"count":len(get_s(sid).get("messages",[]))}

@app.post("/mem-edit")
async def mem_edit(request:Request):
    b=await request.json();sid=b.get("sid","default");pool=b.get("pool","shared")
    entries=get_mem(sid,pool)
    if b.get("action")=="delete":
        entries=[e for e in entries if e["fact"]!=b.get("fact")]
    elif b.get("action")=="edit":
        for i,e in enumerate(entries):
            if e["fact"]==b.get("old"):entries[i]["fact"]=b.get("new");break
    save_mem(sid,pool,entries)
    return{"ok":True,"entries":entries}

@app.post("/download")
async def download(request:Request):
    b=await request.json()
    ft=b.get("type","xlsx");data=b.get("data","");fn=b.get("filename","output")
    if ft=="xlsx":
        from openpyxl import Workbook
        wb=Workbook();ws=wb.active
        for row in data.split("\n"):
            if row.strip():ws.append(row.split(","))
        out=BytesIO();wb.save(out);out.seek(0)
        return StreamingResponse(out,media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",headers={"Content-Disposition":f'attachment; filename="{fn}.xlsx"'})
    elif ft=="pdf":
        from fpdf import FPDF
        p=FPDF();p.add_page();p.set_font("Helvetica",size=11)
        for line in data.split("\n"):p.cell(0,6,line,new_x="LMARGIN",new_y="NEXT")
        out=BytesIO();p.output(dest=out);out.seek(0)
        return StreamingResponse(out,media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="{fn}.pdf"'})
    elif ft=="docx":
        from docx import Document
        d=Document()
        for line in data.split("\n"):d.add_paragraph(line)
        out=BytesIO();d.save(out);out.seek(0)
        return StreamingResponse(out,media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",headers={"Content-Disposition":f'attachment; filename="{fn}.docx"'})
    elif ft=="pptx":
        from pptx import Presentation
        prs=Presentation()
        for line in data.split("\n"):
            sl=prs.slides.add_slide(prs.slide_layouts[1])
            sl.shapes.title.text=line[:50];sl.placeholders[1].text=line
        out=BytesIO();prs.save(out);out.seek(0)
        return StreamingResponse(out,media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",headers={"Content-Disposition":f'attachment; filename="{fn}.pptx"'})
    return{"error":"unsupported"}

HTML=r"""<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bris AI</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Plus Jakarta Sans',system-ui;background:#000;color:#fff;min-height:100vh;display:flex;flex-direction:column}
.hdr{background:#000;border-bottom:1px solid #1a1a2e;padding:12px 14px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:20}
.lg{display:flex;align-items:center;gap:8px}
.lg-i{width:32px;height:32px;background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px}
.lg-t{font-size:15px;font-weight:700}
.hb{display:flex;gap:6px;align-items:center}
.hb-b{padding:5px 10px;border-radius:14px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid #333738;background:transparent;color:#fff}
.hb-b.pro{background:#fff;color:#000;border-color:#fff}
.uc{display:flex;align-items:center;gap:5px;cursor:pointer;padding:4px 10px;border-radius:14px;border:1px solid #333738}
.uc .av{width:20px;height:20px;border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;font-size:9px;font-weight:600;color:#000}
.uc span{font-size:11px;color:#94a3b8}
.so{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;z-index:50}
.so.show{display:block}
.sp{position:fixed;top:0;left:-280px;width:280px;height:100vh;background:#0a0a0f;border-right:1px solid #1a1a2e;transition:left .3s;z-index:60;padding:20px 16px;overflow-y:auto}
.sp.open{left:0}
.sp h4{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;margin:16px 0 8px}
.si{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13px;color:#e2e8f0}
.si:hover{background:#141928}
.si .ic{width:28px;height:28px;border-radius:8px;background:#141928;display:flex;align-items:center;justify-content:center;font-size:13px}
.chat{flex:1;overflow-y:auto;padding:20px 14px;max-width:680px;width:100%;margin:0 auto}
.msg{margin-bottom:20px;animation:fi .25s}
@keyframes fi{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
.mu{text-align:right}
.mu .tx{color:#fff;font-size:14px;line-height:1.6;max-width:85%;display:inline-block;background:#1a1a2e;padding:10px 14px;border-radius:16px 16px 4px 16px}
.mu .img-prev{max-width:150px;max-height:150px;border-radius:10px;margin-bottom:6px;display:block}
.ma .tx{color:#fff;font-size:14px;line-height:1.7}
.ma .tx b{font-weight:700;color:#fff}
.ma .tx h3{margin:12px 0 4px;font-size:15px;font-weight:700;color:#fff}
.tbl-wrap{overflow-x:auto;display:block;margin:10px 0}
.ma .tx table{border-collapse:collapse;font-size:13px;min-width:100%}
.ma .tx th,.ma .tx td{border:1px solid #333738;padding:7px 9px;text-align:left;white-space:nowrap}
.ma .tx th{background:#141928;font-weight:600}
.ma .tx code{background:#141928;padding:2px 5px;border-radius:4px;font-size:12px}
.ma .tx pre{background:#141928;padding:12px;border-radius:10px;overflow-x:auto;margin:10px 0;border:1px solid #333738;position:relative}
.ma .tx pre code{background:none;padding:0}
.ma .tx ul,.ma .tx ol{padding-left:18px;margin:6px 0}
.ma .tx li{margin:3px 0}
.tp{display:flex;gap:4px;padding:8px 0}
.tp span{width:6px;height:6px;background:#fff;border-radius:50%;animation:bo 1.2s infinite}
.tp span:nth-child(2){animation-delay:.2s}
.tp span:nth-child(3){animation-delay:.4s}
@keyframes bo{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-4px)}}
.ib{background:#000;border-top:1px solid #1a1a2e;padding:10px 14px;position:sticky;bottom:0}
.ft{display:flex;flex-wrap:wrap;gap:4px;max-width:680px;margin:0 auto 6px}
.fg{font-size:11px;color:#fff;padding:3px 8px;background:#1a1a2e;border-radius:5px;display:inline-block}
.iw{display:flex;align-items:flex-end;gap:6px;max-width:680px;margin:0 auto;background:rgba(51,55,56,.5);border:1px solid #333738;border-radius:22px;padding:5px 6px 5px 12px;backdrop-filter:blur(10px)}
.iw:focus-within{border-color:#fff}
.ab{width:30px;height:30px;background:none;border:none;color:#fff;font-size:22px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;border-radius:50%;line-height:1}
.iw textarea{flex:1;padding:8px 0;border:none;background:transparent;color:#fff;font-size:14px;font-family:inherit;resize:none;outline:none;max-height:100px;min-height:34px;line-height:1.4}
.iw textarea::placeholder{color:#4b5563}
.sb{width:34px;height:34px;background:#fff;border:none;border-radius:50%;color:#000;font-size:18px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:.12s}
.sb:active{transform:scale(.88)}
.sb:disabled{opacity:.3}
.er{color:#f87171;font-size:13px}
.db{display:inline-flex;align-items:center;gap:4px;padding:8px 14px;background:#1a1a2e;border:1px solid #333738;border-radius:10px;color:#fff;font-size:13px;font-weight:600;cursor:pointer;margin:4px 4px 4px 0;text-decoration:none}
.db:hover{border-color:#fff}
.mo{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:100}
.mo.show{display:flex}
.md{background:#0a0a0f;border:1px solid #333738;border-radius:16px;padding:24px;width:90%;max-width:320px}
.md h3{font-size:15px;margin-bottom:14px;font-weight:600}
.md input,.md select{width:100%;padding:11px 13px;border:1px solid #333738;border-radius:9px;background:#000;color:#fff;font-size:13px;margin-bottom:8px;font-family:inherit;outline:none}
.md input:focus,.md select:focus{border-color:#fff}
.md button{width:100%;padding:12px;background:#fff;border:none;border-radius:9px;color:#000;font-size:14px;font-weight:600;cursor:pointer;margin-top:4px}
.mb{background:#141928;border:1px solid #333738;border-radius:12px;padding:14px;margin:10px 0;font-size:13px;line-height:1.8}
.mb b{color:#fff;font-weight:700}
.mem-item{padding:6px 0;border-bottom:1px solid #1a1a2e;font-size:12px;display:flex;justify-content:space-between;align-items:center}
.mem-item button{background:none;border:none;color:#f87171;font-size:11px;cursor:pointer}
</style></head><body>
<div class="hdr">
<div style="display:flex;align-items:center;gap:10px">
<button class="hb-b" onclick="ts()" style="font-size:16px">&#9776;</button>
<div class="lg"><div class="lg-i">B</div><div class="lg-t">Bris AI</div></div>
</div>
<div class="hb">
<button class="hb-b" id="tb" onclick="tt()">Free</button>
<div class="uc" id="ucWrap" onclick="sl()"><div class="av" id="av">?</div><span id="un">Sign in</span></div>
</div></div>
<div class="so" id="so" onclick="ts()"></div>
<div class="sp" id="sp">
<h4>Menu</h4>
<div class="si" onclick="nc();ts()"><div class="ic">+</div>New Chat</div>
<div class="si" onclick="sm();ts()"><div class="ic">&#9673;</div>Memory</div>
<div class="si" id="siLogin" onclick="sl();ts()"><div class="ic">&#128100;</div>Sign In</div>
<h4>Current</h4>
<div class="si" style="cursor:default"><div class="ic">&#128172;</div><div><div>Active chat</div><div style="font-size:11px;color:#6b7280" id="mc">0 msgs</div></div></div>
</div>
<div class="chat" id="ch">
<div class="msg ma"><div class="tx">Hey. What can I help you with?</div></div>
</div>
<div class="ib">
<div class="ft" id="ft"></div>
<div class="iw">
<button class="ab" onclick="document.getElementById('fi').click()">+</button>
<input type="file" id="fi" hidden multiple accept=".pdf,.doc,.docx,.txt,.csv,.md,.json,.png,.jpg,.jpeg,.webp" onchange="af(this)">
<textarea id="q" rows="1" placeholder="Ask anything..." oninput="ar(this)" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send()}"></textarea>
<button class="sb" id="btn" onclick="send()">&#8593;</button>
</div></div>
<div class="mo" id="lm">
<div class="md">
<h3>Sign in to Bris AI</h3>
<input id="ln" placeholder="Full name">
<input id="le" placeholder="Email" type="email">
<input id="lp" placeholder="Password" type="password">
<select id="lc"><option value="">Country</option><option>Uganda</option><option>Nigeria</option><option>Kenya</option><option>Germany</option><option>UK</option><option>US</option><option>India</option><option>South Africa</option><option>Ghana</option><option>Tanzania</option><option>Rwanda</option><option>Ethiopia</option><option>France</option><option>Other</option></select>
<select id="ll"><option value="">Language</option><option>English</option><option>Swahili</option><option>French</option><option>German</option><option>Spanish</option><option>Arabic</option><option>Hindi</option><option>Other</option></select>
<button onclick="dln()">Continue</button>
</div></div>
<script>
window.onerror=function(m,s,l){var d=document.createElement('div');d.style.cssText='position:fixed;top:60px;left:10px;right:10px;background:#f00;color:#fff;padding:8px;border-radius:6px;font-size:11px;z-index:999';d.textContent='ERR: '+m+' L'+l;document.body.appendChild(d);return true};
var tier='free',files=[],imgPreview=null;
var sid=localStorage.getItem('bris_sid');
if(!sid){sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);localStorage.setItem('bris_sid',sid)}
var usr=JSON.parse(localStorage.getItem('bris_user')||'null');
if(usr){updUI()}
function updUI(){if(usr){document.getElementById('un').textContent=usr.name.split(' ')[0];document.getElementById('av').textContent=usr.name[0].toUpperCase();document.getElementById('siLogin').style.display='none';document.getElementById('ucWrap').onclick=function(){showMemPanel()}}}
function tt(){tier=tier==='free'?'pro':'free';var b=document.getElementById('tb');b.textContent=tier==='free'?'Free':'Pro';b.className='hb-b'+(tier==='pro'?' pro':'')}
function ts(){document.getElementById('sp').classList.toggle('open');document.getElementById('so').classList.toggle('show')}
function ar(el){el.style.height='auto';el.style.height=el.scrollHeight+'px'}
function esc(s){var d=document.createElement('div');d.textContent=s;return d.innerHTML}
function fmt(s){
var h=esc(s);
h=h.replace(/\*\*(.+?)\*\*/g,'<b>$1</b>');
h=h.replace(/^###\s*(.+)$/gm,'<h3>$1</h3>');
h=h.replace(/```[a-z]*\n([\s\S]*?)```/g,'<pre><code>$1</code></pre>');
h=h.replace(/`([^`]+)`/g,'<code>$1</code>');
h=h.replace(/Download:\s*(\S+\.(?:xlsx|pdf|docx|pptx))/g,'<a class="db" href="#" onclick="dlnf(\'$1\');return false">Download: $1</a>');
h=h.replace(/\|(.+)\|/g,function(m){return m});
h=h.replace(/(<table[\s\S]*?<\/table>)/g,'<div class="tbl-wrap">$1</div>');
h=h.replace(/\n/g,'<br>');
return h;
}
function nc(){sid='u_'+Date.now().toString(36)+Math.random().toString(36).slice(2,8);localStorage.setItem('bris_sid',sid);document.getElementById('ch').innerHTML='<div class="msg ma"><div class="tx">Hey. What can I help you with?</div></div>';document.getElementById('q').value='';document.getElementById('q').style.height='auto';files=[];imgPreview=null;document.getElementById('ft').innerHTML='';db.del("mem:"+sid+":incog")}
function sm(){showMemPanel()}
function showMemPanel(){
fetch('/memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:sid})}).then(function(r){return r.json()}).then(function(d){
var c=document.getElementById('ch');
var html='<div class="msg ma"><div class="tx"><div class="mb"><b>Memory</b><br><br><b>Shared:</b><br>';
(d.shared||[]).forEach(function(e){html+='<div class="mem-item"><span>'+esc(e.fact)+' ('+e.cat+')</span><button onclick="delMem(\''+esc(e.fact)+'\',\'shared\')">×</button></div>'});
html+='<br><b>Project:</b><br>';
(d.project||[]).forEach(function(e){html+='<div class="mem-item"><span>'+esc(e.fact)+' ('+e.cat+')</span><button onclick="delMem(\''+esc(e.fact)+'\',\'project\')">×</button></div>'});
html+='<br>Messages: '+d.count+'</div></div></div>';
c.innerHTML+=html;c.scrollTop=c.scrollHeight;
})}
function delMem(fact,pool){fetch('/mem-edit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:sid,pool:pool,action:'delete',fact:fact})})}
function sl(){document.getElementById('lm').classList.add('show')}
function dln(){var n=document.getElementById('ln').value.trim(),e=document.getElementById('le').value.trim(),p=document.getElementById('lp').value.trim(),c=document.getElementById('lc').value,l=document.getElementById('ll').value;if(!n)return;usr={name:n,email:e,pass:p,country:c,lang:l};localStorage.setItem('bris_user',JSON.stringify(usr));updUI();document.getElementById('lm').classList.remove('show');fetch('/profile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:sid,name:n,email:e,country:c,lang:l})})}
function af(inp){
for(var i=0;i<inp.files.length;i++){
var f=inp.files[i];
var isImg=f.name.toLowerCase().match(/\.(png|jpg|jpeg|webp)$/);
files.push({name:f.name,data:null,isImg:isImg});
var r=new FileReader();
r.onload=function(idx){return function(){files[idx].data=r.result}}(files.length-1);
if(isImg){r.readAsDataURL(f);imgPreview=URL.createObjectURL(f)}
else{r.readAsArrayBuffer(f)}
}
rt();inp.value='';
}
function rt(){var h='';for(var i=0;i<files.length;i++)h+='<span class="fg">File: '+esc(files[i].name)+'</span>';document.getElementById('ft').innerHTML=h}
function b64(buf){var b='';var y=new Uint8Array(buf);for(var i=0;i<y.length;i+=8192)b+=String.fromCharCode.apply(null,y.subarray(i,i+8192));return btoa(b)}
function dlnf(fn){var ext=fn.split('.').pop();fetch('/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({type:ext,filename:fn.replace(/\.[^.]+$/,''),data:''})}).then(function(r){return r.blob()}).then(function(bl){var a=document.createElement('a');a.href=URL.createObjectURL(bl);a.download=fn;a.click();URL.revokeObjectURL(a.href)})}
function send(){
var q=document.getElementById('q').value.trim();
if(!q&&files.length===0)return;
document.getElementById('q').value='';document.getElementById('q').style.height='auto';
document.getElementById('btn').disabled=true;
var ch=document.getElementById('ch');
var uh='';
if(imgPreview)uh+='<img class="img-prev" src="'+imgPreview+'">';
if(files.length){var fts='';for(var i=0;i<files.length;i++)fts+='<span class="fg">File: '+esc(files[i].name)+'</span>';uh+='<div class="ft">'+fts+'</div>'}
uh+='<div class="tx">'+esc(q||'(attachment)')+'</div>';
ch.innerHTML+='<div class="msg mu">'+uh+'</div>';
var id='t'+Date.now();
ch.innerHTML+='<div class="msg ma" id="'+id+'"><div class="tx"><div class="tp"><span></span><span></span><span></span></div></div></div>';
ch.scrollTop=ch.scrollHeight;
if(!navigator.onLine){document.getElementById(id).innerHTML='<div class="tx"><span class="er">Offline.</span></div>';document.getElementById('btn').disabled=false;return}
var body={sid:sid,q:q||'(analyze attachment)',tier:tier};
var imgFile=files.find(function(f){return f.isImg});
var txtFile=files.find(function(f){return!f.isImg});
if(imgFile&&imgFile.data){body.file_b64=imgFile.data.replace(/^data:image\/\w+;base64,/,'');body.filename=imgFile.name}
else if(txtFile&&txtFile.data){body.file_b64=b64(txtFile.data);body.filename=txtFile.name}
files=[];imgPreview=null;document.getElementById('ft').innerHTML='';
var el=document.getElementById(id);
el.innerHTML='<div class="tx" id="'+id+'_txt"></div>';
var txtEl=document.getElementById(id+'_txt');
var full='';
var ctrl=new AbortController();
var to=setTimeout(function(){ctrl.abort()},180000);
fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal}).then(function(r){
var reader=r.body.getReader();var dec=new TextDecoder();
function read(){reader.read().then(function(res){
if(res.done){clearTimeout(to);txtEl.innerHTML=fmt(full);document.getElementById('btn').disabled=false;ch.scrollTop=ch.scrollHeight;return}
var t=dec.decode(res.value);
var lines=t.split('\n');
for(var i=0;i<lines.length;i++){
var line=lines[i].trim();
if(line.startsWith('data:')&&line!=='data:[DONE]'){
try{var d=JSON.parse(line.slice(5));if(d.t){full+=d.t;txtEl.innerHTML=fmt(full);ch.scrollTop=ch.scrollHeight}}catch(e){}
}
}
read();
}).catch(function(e){clearTimeout(to);txtEl.innerHTML='<span class="er">Error: '+esc(e.message)+'</span>';document.getElementById('btn').disabled=false})}
read();
}).catch(function(e){clearTimeout(to);var m=(e.name==='AbortError')?'Timed out.':(navigator.onLine?'Error: '+esc(e.message):'Offline.');txtEl.innerHTML='<span class="er">'+m+'</span>';document.getElementById('btn').disabled=false});
var n=document.querySelectorAll('.msg').length;
document.getElementById('mc').textContent=n+' msgs';
}
window.addEventListener('offline',function(){document.getElementById('q').placeholder='Offline'});
window.addEventListener('online',function(){document.getElementById('q').placeholder='Ask anything...'});
</script></body></html>"""

if __name__=="__main__":
    import uvicorn
    print(f"Binding to port {os.environ.get('PORT',8080)}...",flush=True)
    uvicorn.run(app,host="0.0.0.0",port=int(os.environ.get("PORT",8080)))   
