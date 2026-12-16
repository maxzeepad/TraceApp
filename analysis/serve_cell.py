# Cell 7: open Trace in its own browser tab (for full screen, filming and demos)
# Runs a tiny web server inside Colab. The page talks to the same analysis as Cells 2 and 3.
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from google.colab import output

PORT = 8765
API = {"trace.ping": ping, "trace.chunk": receive_chunk, "voice.analyze": analyze,
       "eye.analyze": eye_analyze, "hand.analyze": hand_analyze}


class TraceHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] not in ("/", "/index.html"):
            return self.send_error(404)
        with open("trace_app.html", encoding="utf-8") as fh:
            html = fh.read().replace("<body", "<script>window.TRACE_SERVER = true;</script>\n<body", 1)
        self._send("text/html; charset=utf-8", html.encode())

    def do_POST(self):
        name = self.path.split("?")[0].rsplit("/", 1)[-1]
        if name not in API:
            return self.send_error(404)
        args = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"[]")
        try:
            data = API[name](*args).data
        except Exception as e:
            data = {"error": f"{type(e).__name__}: {e}"}
        self._send("application/json", json.dumps(data).encode())

    def _send(self, ctype, body):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if "trace_server" in globals():          # running this cell again restarts the server
    trace_server.shutdown()
    trace_server.server_close()
trace_server = ThreadingHTTPServer(("0.0.0.0", PORT), TraceHandler)
threading.Thread(target=trace_server.serve_forever, daemon=True).start()
print("Trace is running. Click the link below to open it in a new tab, then press the app's Full screen button.")
output.serve_kernel_port_as_window(PORT, path="/")
