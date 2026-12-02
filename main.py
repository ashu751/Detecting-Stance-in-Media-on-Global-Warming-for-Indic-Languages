"""FastAPI service: web page + JSON API + CSV batch endpoint.

  GET  /              web interface (single comment, or upload input.csv)
  GET  /health        liveness + which models are loaded
  POST /predict       {"text": "..."}                      -> label + class probabilities
  POST /predict_batch {"texts": ["...", "..."]}            -> list of the above
  POST /predict_csv   multipart file=input.csv (Id,text)   -> output_<group_id>.csv (Id,label)
  Interactive API docs: /docs
"""
import io
import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from stance import LABELS, MockEnsemble, StanceEnsemble
from stance.io import check_output, read_input, to_output

MODEL_SOURCE = os.environ.get("MODEL_REPO", "models/export")   # local folder or Hugging Face repo id
GROUP_ID = os.environ.get("GROUP_ID", "GROUP_ID")
MAX_ROWS = int(os.environ.get("MAX_ROWS", "5000"))
state = {}


@asynccontextmanager
async def lifespan(app):
    state["model"] = MockEnsemble() if os.environ.get("STANCE_MOCK") == "1" else StanceEnsemble(MODEL_SOURCE)
    yield


app = FastAPI(title="Indic Climate Stance Detection", version="1.0", lifespan=lifespan)


class One(BaseModel):
    text: str


class Many(BaseModel):
    texts: list[str]


def _pack(texts, probs):
    return [{"text": t, "label": LABELS[int(p.argmax())], "probabilities": {l: round(float(v), 4) for l, v in zip(LABELS, p)}}
            for t, p in zip(texts, probs)]


@app.get("/health")
def health():
    return {"status": "ok", "models": state["model"].names, "labels": LABELS}


@app.post("/predict")
def predict(body: One):
    if not body.text.strip():
        raise HTTPException(400, "text is empty")
    return _pack([body.text], state["model"].predict_proba([body.text]))[0]


@app.post("/predict_batch")
def predict_batch(body: Many):
    if not body.texts or len(body.texts) > MAX_ROWS:
        raise HTTPException(400, f"send between 1 and {MAX_ROWS} texts")
    return _pack(body.texts, state["model"].predict_proba(body.texts))


@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...), group_id: str = GROUP_ID):
    try:
        inp = read_input(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(400, f"could not read input file: {e}")
    if len(inp) > MAX_ROWS:
        raise HTTPException(400, f"at most {MAX_ROWS} rows per upload")
    out = to_output(inp["Id"], state["model"].predict(inp["text"].tolist()))
    check_output(inp, out)
    return Response(out.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="output_{group_id}.csv"'})


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Climate stance detection (Hindi / Bengali)</title>
<style>
:root{--bg:#fafaf8;--fg:#1c1c1a;--card:#fff;--line:#d9d9d2;--accent:#1d6b4f}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ececE6;--card:#202020;--line:#3a3a36;--accent:#5fc29a}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.4rem;margin:.2rem 0}.claim{padding:10px 14px;border-left:4px solid var(--accent);background:var(--card);margin:12px 0}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
textarea{width:100%;box-sizing:border-box;min-height:100px;font:inherit;padding:10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg)}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;cursor:pointer;margin-top:8px}
.bar{height:10px;background:var(--line);border-radius:5px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--accent)}
.row{display:grid;grid-template-columns:80px 1fr 56px;gap:10px;align-items:center;margin:6px 0}
#label{font-size:1.3rem;font-weight:600}small{opacity:.7}
</style></head><body><main>
<h1>Stance detection on climate comments (Hindi / Bengali)</h1>
<div class="claim">Claim: <b>Climate change and global warming is a serious concern.</b><br><small>Labels: Favour, Against, None</small></div>
<section><h2 style="font-size:1.05rem">Single comment</h2>
<textarea id="t" placeholder="Paste a Hindi, Bengali, Hinglish or Banglish comment"></textarea>
<button onclick="go()">Predict stance</button>
<div id="res" style="margin-top:12px"></div></section>
<section><h2 style="font-size:1.05rem">Batch file</h2>
<p><small>Upload <code>input.csv</code> with columns <code>Id,text</code>. You get back <code>output_&lt;group_id&gt;.csv</code> with columns <code>Id,label</code>.</small></p>
<input type="file" id="f" accept=".csv"> <input id="g" placeholder="group id" size="8">
<button onclick="up()">Predict file</button> <span id="msg"></span></section>
<p><small>API docs at <a href="/docs">/docs</a>, health check at <a href="/health">/health</a>.</small></p>
<script>
async function go(){const t=document.getElementById('t').value;if(!t.trim())return;
 const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t})});
 const d=await r.json();if(!r.ok){res.textContent=d.detail;return}
 res.innerHTML='<div id="label">'+d.label+'</div>'+Object.entries(d.probabilities).map(([k,v])=>
 '<div class="row"><span>'+k+'</span><div class="bar"><i style="width:'+(v*100)+'%"></i></div><span>'+(v*100).toFixed(1)+'%</span></div>').join('')}
async function up(){const f=document.getElementById('f').files[0];if(!f){msg.textContent='choose a file';return}
 const g=(document.getElementById('g').value||'GROUP_ID').trim();msg.textContent='working...';
 const fd=new FormData();fd.append('file',f);const r=await fetch('/predict_csv?group_id='+encodeURIComponent(g),{method:'POST',body:fd});
 if(!r.ok){msg.textContent=(await r.json()).detail;return}
 const b=await r.blob();const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='output_'+g+'.csv';a.click();msg.textContent='done'}
</script></main></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
