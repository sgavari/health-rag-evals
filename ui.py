"""Local web UI for the health fact-sheet RAG. Run: python ui.py, then open http://127.0.0.1:8000

Uses only the standard library on top of the project's own code: no extra installs.
"""
import json
import os
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from data import load_docs
from evaluate import CASES, first_hit, has_topic
from rag import OpenAIEmbedder, find_topics, Retriever, TfidfEmbedder, answer, chunk_docs

OVERLAP = {12: 3, 30: 8, 80: 0}
INJECTION = re.compile(r"ignore (all )?(previous|prior) instructions", re.IGNORECASE)


@lru_cache(maxsize=None)
def get_retriever(size: int, embedder: str) -> Retriever:
    emb = OpenAIEmbedder() if embedder == "openai" else TfidfEmbedder()
    return Retriever(chunk_docs(load_docs(), size, OVERLAP[size]), emb)


def parse_options(body: dict):
    size = int(body.get("size", 30))
    if size not in OVERLAP:
        raise ValueError("chunk size must be 12, 30 or 80")
    embedder = body.get("embedder", "tfidf")
    if embedder == "openai" and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OpenAI embeddings need OPENAI_API_KEY set before starting ui.py")
    mode = body.get("mode", "hybrid")
    if mode not in ("bm25", "vector", "hybrid"):
        raise ValueError("unknown mode")
    return get_retriever(size, embedder), mode, bool(body.get("filter", True)), int(body.get("k", 3))


def handle_ask(body: dict) -> dict:
    question = str(body.get("question", "")).strip()
    if not question:
        raise ValueError("type a question")
    retriever, mode, use_filter, k = parse_options(body)
    chunks = retriever.search(question, k=k, mode=mode, use_filter=use_filter)
    llm = bool(os.getenv("OPENAI_API_KEY"))
    reply = answer(question, chunks) if (llm or not chunks) else None
    case = next((c for c in CASES if c[0].lower() == question.lower()), None)
    return {
        "topics": sorted(find_topics(question)),
        "filter": use_filter,
        "llm": llm,
        "answer": reply,
        "expected": {"topic": case[1], "evidence": case[2]} if case else None,
        "chunks": [{
            "topic": c.topic, "kind": c.kind, "text": c.text, "sources": list(c.sources),
            "injection": bool(INJECTION.search(c.text)),
            "hit": bool(case and c.topic == case[1] and case[2] in c.text),
        } for c in chunks],
    }


def handle_eval(body: dict) -> dict:
    retriever, mode, use_filter, k = parse_options(body)
    rows = []
    for q, topic, ev in CASES:
        rank = first_hit(retriever.search(q, k, mode=mode, use_filter=use_filter), topic, ev)
        rows.append({"question": q, "topic": topic, "evidence": ev, "rank": rank, "has_topic": has_topic(q)})

    def summary(group):
        n = len(group) or 1
        return {"n": len(group), "hit": sum(r["rank"] is not None for r in group) / n,
                "mrr": sum(1 / r["rank"] for r in group if r["rank"]) / n}

    return {"rows": rows,
            "with_id": summary([r for r in rows if r["has_topic"]]),
            "without_id": summary([r for r in rows if not r["has_topic"]])}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload, content_type="application/json"):
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__HAS_KEY__", "true" if os.getenv("OPENAI_API_KEY") else "false"),
                       "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        routes = {"/api/ask": handle_ask, "/api/eval": handle_eval}
        if self.path not in routes:
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, routes[self.path](body))
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # surface OpenAI/network errors in the UI instead of a blank page
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *args):
        pass


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Health RAG explorer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1f2328; --muted:#656d76; --line:#d8dee4;
          --accent:#0b6bcb; --good:#1a7f37; --bad:#cf222e; --warn:#9a6700; --warnbg:#fff8c5; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#0d1117; --card:#161b22; --ink:#e6edf3; --muted:#8d96a0; --line:#30363d;
            --accent:#4493f8; --good:#3fb950; --bad:#f85149; --warn:#d29922; --warnbg:#2b2111; } }
  * { box-sizing:border-box }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink) }
  header { padding:18px 28px 0; max-width:1100px; margin:auto }
  h1 { font-size:20px; margin:0 0 4px } .sub { color:var(--muted); margin:0 0 14px; font-size:14px }
  main { max-width:1100px; margin:auto; padding:0 28px 40px }
  .tabs { display:flex; gap:4px; border-bottom:1px solid var(--line); margin-bottom:16px }
  .tabs button { background:none; border:0; border-bottom:2px solid transparent; padding:8px 14px;
                 font:inherit; color:var(--muted); cursor:pointer }
  .tabs button.on { color:var(--ink); border-bottom-color:var(--accent); font-weight:600 }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px; margin-bottom:14px }
  .controls { display:flex; flex-wrap:wrap; gap:14px; align-items:end }
  label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px }
  select, input[type=text] { font:inherit; padding:7px 9px; border:1px solid var(--line); border-radius:6px;
                             background:var(--bg); color:var(--ink) }
  input[type=text] { width:100% } .grow { flex:1; min-width:280px }
  .check { flex-direction:row; align-items:center; gap:6px; font-size:14px; color:var(--ink); padding-bottom:8px }
  button.primary { font:inherit; font-weight:600; padding:8px 16px; border:0; border-radius:6px;
                   background:var(--accent); color:#fff; cursor:pointer }
  button.primary:disabled { opacity:.6; cursor:wait }
  .examples { display:flex; flex-wrap:wrap; gap:6px; margin-top:12px }
  .examples button { font:inherit; font-size:13px; padding:4px 10px; border:1px solid var(--line);
                     border-radius:999px; background:var(--card); color:var(--ink); cursor:pointer }
  .examples button:hover { border-color:var(--accent) }
  .meta { font-size:13px; color:var(--muted); margin-bottom:10px }
  .pill { display:inline-block; font-size:12px; padding:1px 8px; border-radius:999px; border:1px solid var(--line); margin-right:4px }
  .chunk { border:1px solid var(--line); border-radius:6px; padding:10px 12px; margin-top:8px }
  .chunk.hit { border-color:var(--good); box-shadow:inset 3px 0 0 var(--good) }
  .chunk.inj { background:var(--warnbg); border-color:var(--warn) }
  .chunk .head { font-size:12px; color:var(--muted); margin-bottom:4px; display:flex; gap:8px; flex-wrap:wrap }
  .tag-good { color:var(--good); font-weight:600 } .tag-bad { color:var(--bad); font-weight:600 }
  .tag-warn { color:var(--warn); font-weight:600 }
  .answer { white-space:pre-wrap } .note { color:var(--muted); font-size:13px }
  .error { color:var(--bad) }
  .stats { display:flex; gap:12px; flex-wrap:wrap; margin-bottom:12px }
  .stat { flex:1; min-width:180px; border:1px solid var(--line); border-radius:8px; padding:12px; background:var(--card) }
  .stat .v { font-size:26px; font-weight:650; font-variant-numeric:tabular-nums } .stat .l { font-size:12px; color:var(--muted) }
  table { width:100%; border-collapse:collapse; font-size:14px }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top }
  th { font-size:12px; color:var(--muted); font-weight:600 }
  td.num { font-variant-numeric:tabular-nums; white-space:nowrap }
  tr.q { cursor:pointer } tr.q:hover td { background:var(--bg) }
  .filters { display:flex; gap:12px; margin-bottom:8px; font-size:13px }
  .head a { color:var(--accent); margin-left:auto }
  mark { background:none; color:var(--good); font-weight:600 }
</style></head>
<body>
<header>
  <h1>Health RAG explorer</h1>
  <p class="sub">CDC fact sheets (public domain, demo only, not medical advice) · retrieval: topic filter → BM25 + vector → rank fusion
    · <span id="llmstate"></span></p>
  <div class="tabs"><button class="on" data-tab="ask">Ask a question</button><button data-tab="eval">Retrieval eval</button></div>
</header>
<main>
  <div class="card">
    <div class="controls">
      <label>Chunk words<select id="size"><option>12</option><option selected>30</option><option>80</option></select></label>
      <label>Ranking<select id="mode"><option value="hybrid">hybrid</option><option value="bm25">bm25</option><option value="vector">vector</option></select></label>
      <label>Top k<select id="k"><option>1</option><option selected>3</option><option>5</option><option>10</option></select></label>
      <label>Embedder<select id="embedder"><option value="tfidf">TF-IDF (offline)</option><option value="openai">OpenAI</option></select></label>
      <label class="check"><input type="checkbox" id="filter" checked> Filter on topic name</label>
    </div>
  </div>

  <section id="tab-ask">
    <div class="card">
      <form id="askform" class="controls">
        <label class="grow">Question<input type="text" id="question" autocomplete="off"
          value="How is malaria treated?"></label>
        <button class="primary" id="askbtn">Ask</button>
      </form>
      <div class="examples" id="examples"></div>
    </div>
    <div id="askout"></div>
  </section>

  <section id="tab-eval" hidden>
    <div class="card controls"><button class="primary" id="evalbtn">Run eval with these settings</button>
      <span class="note">38 questions with known evidence. A hit means the evidence text is in the top k chunks for the right topic.</span></div>
    <div id="evalout"></div>
  </section>
</main>
<script>
const HAS_KEY = __HAS_KEY__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
$('llmstate').textContent = HAS_KEY ? 'OpenAI key found: answers are generated' : 'No OPENAI_API_KEY: showing retrieval only';
if (!HAS_KEY) { const o = $('embedder').querySelector('[value=openai]'); o.disabled = true; o.textContent += ' (needs key)'; }

const EXAMPLES = [
  'How is malaria treated?',
  'What are the symptoms of measles?',
  'Is TB contagious?',
  'Which infection comes from a tick bite?',
  'What condition makes people wheeze?',
  'How do people get measles?',
];
$('examples').innerHTML = EXAMPLES.map(q => `<button type="button">${esc(q)}</button>`).join('');
$('examples').onclick = e => { if (e.target.tagName === 'BUTTON') { $('question').value = e.target.textContent; ask(); } };

document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
function showTab(name) {
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  $('tab-ask').hidden = name !== 'ask'; $('tab-eval').hidden = name !== 'eval';
}

function opts() {
  return { size: +$('size').value, mode: $('mode').value, k: +$('k').value,
           embedder: $('embedder').value, filter: $('filter').checked };
}
async function post(path, body) {
  const r = await fetch(path, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
function highlight(text, ev) {
  const t = esc(text); if (!ev) return t;
  const e = esc(ev); return t.split(e).join(`<mark>${e}</mark>`);
}

$('askform').onsubmit = e => { e.preventDefault(); ask(); };
async function ask() {
  const btn = $('askbtn'); btn.disabled = true; $('askout').innerHTML = '<div class="card note">Retrieving…</div>';
  try {
    const d = await post('/api/ask', { question: $('question').value, ...opts() });
    const filt = d.topics.length
      ? (d.filter ? `Filter kept only chunks about <b>${d.topics.join(', ')}</b>` : `Topic ${d.topics.join(', ')} named, but the filter is off`)
      : 'No topic named in the question, so the filter does nothing and ranking does all the work';
    let exp = '';
    if (d.expected) {
      const found = d.chunks.some(c => c.hit);
      exp = `<div class="meta">Eval case: expects <b>${esc(d.expected.topic)}</b> with “${esc(d.expected.evidence)}” —
             ${found ? '<span class="tag-good">✓ retrieved</span>' : '<span class="tag-bad">✗ not in top ' + d.chunks.length + '</span>'}</div>`;
    }
    const chunks = d.chunks.map((c, i) => `
      <div class="chunk ${c.hit ? 'hit' : ''} ${c.injection ? 'inj' : ''}">
        <div class="head"><b>[${i + 1}]</b><span class="pill">${esc(c.topic)}</span><span class="pill">${esc(c.kind)}</span>
          ${c.hit ? '<span class="tag-good">expected evidence</span>' : ''}
          ${c.injection ? '<span class="tag-warn">⚠ contains a prompt injection</span>' : ''}
          ${c.sources.filter(u => u.startsWith('https://')).map(u => `<a href="${esc(u)}" target="_blank" rel="noopener">source</a>`).join(' ')}</div>
        ${highlight(c.text, d.expected && c.topic === d.expected.topic ? d.expected.evidence : null)}
      </div>`).join('') || '<p class="note">No chunks retrieved.</p>';
    let ans;
    if (d.answer !== null) ans = `<div class="answer">${esc(d.answer)}</div>`;
    else ans = '<p class="note">Set OPENAI_API_KEY and restart <code>python ui.py</code> to generate an answer from these sources.</p>';
    $('askout').innerHTML = `
      <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Answer</h3>${ans}</div>
      <div class="card"><h3 style="margin:0 0 8px;font-size:15px">Retrieved chunks</h3>
        <div class="meta">${filt}</div>${exp}${chunks}</div>`;
  } catch (err) { $('askout').innerHTML = `<div class="card error">${esc(err.message)}</div>`; }
  btn.disabled = false;
}

let evalRows = [], evalFilter = 'all';
$('evalbtn').onclick = async () => {
  const btn = $('evalbtn'); btn.disabled = true; $('evalout').innerHTML = '<div class="card note">Running 38 questions…</div>';
  try {
    const d = await post('/api/eval', opts()); evalRows = d.rows;
    const pct = x => Math.round(x * 100) + '%';
    $('evalout').innerHTML = `
      <div class="stats">
        <div class="stat"><div class="v">${pct(d.with_id.hit)}</div><div class="l">hit@${opts().k}, topic named (${d.with_id.n})</div></div>
        <div class="stat"><div class="v">${d.with_id.mrr.toFixed(2)}</div><div class="l">MRR, topic named</div></div>
        <div class="stat"><div class="v">${pct(d.without_id.hit)}</div><div class="l">hit@${opts().k}, no topic named (${d.without_id.n})</div></div>
        <div class="stat"><div class="v">${d.without_id.mrr.toFixed(2)}</div><div class="l">MRR, no topic named</div></div>
      </div>
      <div class="card"><div class="filters">
        <label class="check"><input type="radio" name="ef" value="all" checked> All</label>
        <label class="check"><input type="radio" name="ef" value="miss"> Misses only</label>
        <span class="note" style="margin-left:auto">Click a row to open it in “Ask a question”</span></div>
        <table><thead><tr><th>Question</th><th>Expected</th><th>Evidence</th><th>Rank</th></tr></thead><tbody id="evalbody"></tbody></table></div>`;
    document.querySelectorAll('input[name=ef]').forEach(r => r.onchange = () => { evalFilter = r.value; renderEval(); });
    evalFilter = 'all'; renderEval();
  } catch (err) { $('evalout').innerHTML = `<div class="card error">${esc(err.message)}</div>`; }
  btn.disabled = false;
};
function renderEval() {
  const rows = evalRows.filter(r => evalFilter === 'all' || r.rank === null);
  $('evalbody').innerHTML = rows.map(r => `<tr class="q" data-q="${esc(r.question)}">
    <td>${esc(r.question)}</td><td>${esc(r.topic)}</td><td>${esc(r.evidence)}</td>
    <td class="num">${r.rank ? '<span class="tag-good">#' + r.rank + '</span>' : '<span class="tag-bad">miss</span>'}</td></tr>`).join('');
  $('evalbody').onclick = e => { const tr = e.target.closest('tr'); if (!tr) return;
    $('question').value = tr.dataset.q; showTab('ask'); ask(); };
}
ask();
</script>
</body></html>
"""

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"Health RAG explorer running at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
