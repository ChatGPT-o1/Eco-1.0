#!/usr/bin/env python3
"""Local web page for typing into the n-gram model. Standard library only.

  python -I serve.py --model runs/demo.pkl        # then open http://127.0.0.1:8000

Binds to 127.0.0.1, so only this machine can reach it. Use --host 0.0.0.0 only on a network you trust:
there is no login.
"""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram

MAX_PROMPT_CHARS = 4000
MAX_BYTES = 1000  # each byte costs about 256 * order dictionary lookups, so keep requests short

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>n-gram predictor</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { font-size: 1.4rem; margin-bottom: .3rem; }
  .muted { color: #666; font-size: 13px; }
  textarea { width: 100%; height: 180px; box-sizing: border-box; padding: .6rem;
             font: 14px/1.4 ui-monospace, Menlo, Consolas, monospace; }
  .row { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; margin: .6rem 0; }
  input[type=number] { width: 5.5rem; }
  button { padding: .5rem 1.2rem; font-size: 15px; cursor: pointer; }
  #out { white-space: pre-wrap; font: 14px/1.4 ui-monospace, Menlo, Consolas, monospace;
         background: #f6f6f6; padding: 1rem; border-radius: 6px; min-height: 4rem; }
  #gen { color: #0a5bd3; background: #e8f0ff; }
</style>
</head>
<body>
<h1>n-gram predictor</h1>
<p class="muted">Type code or text. The model continues it one byte at a time, using counts from its training data.
Blue is generated. Press Ctrl+Enter to run.</p>
<textarea id="prompt" placeholder="def fib(n):"></textarea>
<div class="row">
  <label>bytes <input id="n" type="number" value="160" min="1" max="1000"></label>
  <label>temperature <input id="temp" type="number" value="0.7" min="0" step="0.1"></label>
  <label>seed <input id="seed" type="number" value="0"></label>
  <button id="go">Continue</button>
  <span id="status" class="muted"></span>
</div>
<div id="out"></div>
<script>
const $ = (id) => document.getElementById(id);

async function run() {
  $('go').disabled = true;
  $('status').textContent = 'generating...';
  const prompt = $('prompt').value;
  try {
    const r = await fetch('/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt, bytes: Number($('n').value), temp: Number($('temp').value), seed: Number($('seed').value),
      }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    const out = $('out');
    out.textContent = '';
    out.append(document.createTextNode(prompt));
    const gen = document.createElement('span');
    gen.id = 'gen';
    gen.textContent = data.generated;  // textContent, never innerHTML: model output is untrusted text
    out.append(gen);
    $('status').textContent = `${data.generated.length} characters in ${data.seconds}s`;
  } catch (err) {
    $('status').textContent = 'error: ' + err.message;
  } finally {
    $('go').disabled = false;
  }
}

$('go').addEventListener('click', run);
$('prompt').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run();
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    model = None          # set by main()
    lock = threading.Lock()  # one generation at a time

    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/generate":
            return self._send(404, "not found", "text/plain; charset=utf-8")
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(req.get("prompt", ""))[:MAX_PROMPT_CHARS].encode("utf-8")
            n_bytes = max(1, min(int(req.get("bytes", 160)), MAX_BYTES))
            temp = max(0.0, float(req.get("temp", 0.0)))
            seed = int(req.get("seed", 0))
        except (ValueError, TypeError, json.JSONDecodeError) as err:
            return self._json(400, {"error": f"bad request: {err}"})

        t0 = time.time()
        with Handler.lock:
            out = Handler.model.generate(prompt, n_bytes, temp, seed)
        self._json(200, {"generated": out.decode("utf-8", errors="replace"),
                         "seconds": round(time.time() - t0, 2)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model file from `ngram.py train`")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    Handler.model = ngram.load(a.model)
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"serving {a.model} (order {Handler.model.order}) at http://{a.host}:{a.port}  (Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
