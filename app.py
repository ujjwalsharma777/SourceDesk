import json
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from rag import ROOT, Index, chunks, samples, answer

PORT = 8765
STATE = ROOT / ".data" / "active.json"
index = None


class App(BaseHTTPRequestHandler):
    def send(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.end_headers()
        self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

    def do_GET(self):
        self.send((ROOT/"index.html").read_bytes(), "text/html")

    def do_POST(self):
        global index
        if self.headers.get("Host") != f"127.0.0.1:{PORT}" or self.headers.get("X-Desk") != "1":
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 30000000:
                raise ValueError("Use a smaller batch.")
            data = self.rfile.read(size)
            if self.path == "/upload":
                files = json.loads(data)
                if not 1 <= len(files) <= 10:
                    raise ValueError("Select 1–10 documents.")
                rows = []
                for item in files:
                    name = item["name"]
                    raw = base64.b64decode(item["data"], validate=True)
                    if len(raw)>5000000 or not name.lower().endswith((".pdf", ".md", ".txt")):
                        raise ValueError("Choose PDF, TXT or MD up to 5 MB each.")
                    rows.extend(chunks(name, raw))
                if len(rows)>500:
                    raise ValueError("Use at most 500 passages per library.")
                index = Index(rows)
            elif self.path == "/reset":
                index = Index(samples())
            elif index is None:
                index = Index(json.loads(STATE.read_text()) if STATE.exists() else samples())
            if self.path in ("/upload", "/reset"):
                tmp = STATE.with_suffix(".tmp")
                tmp.write_text(json.dumps(index.rows))
                tmp.replace(STATE)
            result = dict(files=sorted({r["file"] for r in index.rows}), count=len(index.rows), library=index.name)
            if self.path == "/ask":
                body = json.loads(data)
                question = body["q"].strip()
                if not 0 < len(question) <= 500:
                    raise ValueError("Enter a question of up to 500 characters.")
                if body.get("library") != index.name:
                    raise ValueError("Library changed. Reload the page.")
                history = body.get("history", [])[-3:]
                context = "\n".join(str(t["q"])[:300]+" — "+str(t["answer"])[:350] for t in history)
                query = question
                if history:
                    from rag import ollama, MODEL
                    query = ollama("chat", model=MODEL, stream=False, think=False,
                        options=dict(temperature=0,num_predict=100),
                        messages=[dict(role="system",content="Rewrite the last question as a standalone search question. Resolve references using prior turns. If independent, repeat unchanged. Output only the question."),
                        dict(role="user",content=context+"\nLast question: "+question)])["message"]["content"].strip() or question
                hits = index.search(query, body["mode"])
                result["query"] = query
                result.update(hits=hits, answer=answer(query, hits))
            self.send(result)
        except ValueError as err:
            self.send(dict(error=str(err)), status=400)
        except Exception as err:
            print(err, flush=True)
            self.send(dict(error="Check Ollama, both models and the document format. See terminal for details."), status=500)


if __name__ == "__main__":
    print(f"SourceDesk at http://127.0.0.1:{PORT}")
    HTTPServer(("127.0.0.1", PORT), App).serve_forever()

