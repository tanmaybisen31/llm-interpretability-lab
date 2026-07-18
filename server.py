"""
server.py — live logit lens. Loads both models ONCE, then serves the widget and
answers custom-text requests from the UI.

Run:   python server.py
Then open:   http://localhost:8123

The page's text box POSTs your prompt here; the server runs the logit lens on
both models and returns the per-layer data, which the UI renders just like the
presets. Models stay in memory, so each new prompt returns in a second or two.
"""

import base64
import json
import os
import threading
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import lens

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8123"))
LOCK = threading.Lock()   # serialize model access (one request touches the model at a time)

_IMG_PIPE = None
def image_pipe():
    """Lazy-load SD-Turbo on the M5 GPU (MPS). Small (~2.5GB), 1-4 step generation."""
    global _IMG_PIPE
    if _IMG_PIPE is None:
        import torch
        from diffusers import AutoPipelineForText2Image
        print("Loading SD-Turbo (first image request; downloads ~2.5GB once)...")
        p = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16)
        _IMG_PIPE = p.to("mps")
        print("SD-Turbo ready.")
    return _IMG_PIPE

print("Loading models (cached after first run)...")
BUNDLES = lens.load_models()
print(f"Ready. Open http://localhost:{PORT}")


class Handler(BaseHTTPRequestHandler):
    CTYPES = {
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".png": "image/png", ".ico": "image/x-icon", ".svg": "image/svg+xml",
    }

    def log_message(self, *a):           # quieter console
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/"):
            with LOCK:                       # API work serialized; connections still concurrent
                return self._route(u)
        return self._route(u)

    def _route(self, u):
        if u.path in ("/", "/index.html"):
            return self._file("index.html", "text/html; charset=utf-8")
        # serve the other tabs + assets straight from this folder (path-traversal safe)
        if not u.path.startswith("/api/"):
            name = os.path.normpath(u.path.lstrip("/"))
            full = os.path.abspath(os.path.join(HERE, name))
            ext = os.path.splitext(name)[1].lower()
            if (ext in self.CTYPES and os.path.commonpath([HERE, full]) == HERE
                    and os.path.isfile(full)):
                return self._file(name, self.CTYPES[ext])
        if u.path == "/api/run":
            qs = parse_qs(u.query)
            text = qs.get("text", [""])[0]
            answer = qs.get("answer", [""])[0]
            if not text.strip():
                return self._json({"error": "empty prompt"}, code=400)
            models = {}
            for key, bundle in BUNDLES.items():
                res = lens.logit_lens(bundle, text)
                models[key] = {
                    "name": bundle["name"],
                    "num_layers": res["num_layers"],
                    "questions": [{"prompt": text, "type": "your text",
                                   "answer": answer, "layers": res["layers"]}],
                }
            return self._json({"models": models})
        if u.path == "/api/image":
            qs = parse_qs(u.query)
            text = qs.get("text", [""])[0]
            steps = max(1, min(8, int(qs.get("steps", ["2"])[0])))
            if not text.strip():
                return self._json({"error": "empty prompt"}, code=400)
            import time as _t
            t0 = _t.time()
            img = image_pipe()(prompt=text, num_inference_steps=steps, guidance_scale=0.0).images[0]
            buf = BytesIO(); img.save(buf, "PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            return self._json({"image": "data:image/png;base64," + b64,
                               "seconds": round(_t.time() - t0, 1), "steps": steps})
        if u.path == "/api/chat":
            qs = parse_qs(u.query)
            try:
                msgs = json.loads(qs.get("msgs", ["[]"])[0])
            except Exception:
                return self._json({"error": "bad messages"}, code=400)
            max_new = max(1, min(512, int(qs.get("max", ["200"])[0])))
            temp = float(qs.get("temp", ["0"])[0])
            mode = qs.get("mode", ["chat"])[0]
            if not msgs:
                return self._json({"error": "no message"}, code=400)
            reply = lens.chat(BUNDLES["qwen"], msgs, max_new, temp, mode)
            return self._json({"reply": reply})
        if u.path == "/api/steer":
            qs = parse_qs(u.query)
            text = qs.get("text", [""])[0]
            pos = [l for l in qs.get("pos", [""])[0].split("\n") if l.strip()]
            neg = [l for l in qs.get("neg", [""])[0].split("\n") if l.strip()]
            k = float(qs.get("k", ["14"])[0])
            layer = int(qs.get("layer", ["14"])[0])
            mode = qs.get("mode", ["raw"])[0]
            mx = max(8, min(400, int(qs.get("max", ["80"])[0])))
            if not text.strip() or len(pos) < 1 or len(neg) < 1:
                return self._json({"error": "need a prompt + at least one positive and one negative example"}, code=400)
            b = BUNDLES["qwen"]
            nlayers = b["model"].config.num_hidden_layers
            clamp = lambda L: max(0, min(nlayers - 1, L))
            layer = clamp(layer)                          # build layer (direction measured here)
            # optional list of injection layers; falls back to the single build layer
            raw_layers = qs.get("layers", [""])[0]
            inject = [clamp(int(x)) for x in raw_layers.split(",") if x.strip().lstrip("-").isdigit()]
            inject = sorted(set(inject))[:8] or [layer]   # dedup, cap at 8
            meter_unit = lens.build_direction(b, pos, neg, layer)            # ruler for the meter
            # native per-layer directions: each inject layer builds its own direction
            injections = [(L, lens.build_direction(b, pos, neg, L)) for L in inject]
            results = []
            for knob in (-k, 0.0, k):
                t, m = lens.steer_generate(b, text, injections, knob, meter_unit, max_new_tokens=mx, mode=mode)
                results.append({"knob": knob, "meter": round(m, 2), "text": t})
            tr = lens.trace(b, text, injections, k, meter_unit, mode=mode)
            return self._json({"build_layer": layer, "inject_layers": inject,
                               "mode": mode, "results": results, "trace": tr})
        if u.path == "/api/attn":
            qs = parse_qs(u.query)
            text = qs.get("text", [""])[0]
            if not text.strip():
                return self._json({"error": "empty prompt"}, code=400)
            res = lens.attention(BUNDLES["qwen"], text)
            res["prompt"] = text
            return self._json(res)
        self.send_error(404)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, name, ctype):
        try:
            with open(os.path.join(HERE, name), "rb") as f:
                data = f.read()
        except OSError:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
