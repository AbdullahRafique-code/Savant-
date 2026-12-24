"""Run the presentation copy with python -m frontend.demo. The local desk is separate."""
from collections import OrderedDict, deque
from pathlib import Path
from time import monotonic
import json
import os
import re
import secrets
import subprocess
import threading

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from frontend import app as desk
from model.chat_format import chat_prompt
from model.instruction_finetuning import prompt
from rag.assistant import answer_paper
from rag.metadata import field
from rag.retriever import TOKEN as desk_tokenizer

ROOT = Path(os.environ.get("SAVANT_RUNTIME", r"D:\SavantLLM"))
ASSETS = ROOT / "DemoRuntime"
EXE = ROOT / "llama-b13267" / "llama-completion.exe"
INSTRUCT = ROOT / "HubRelease" / "Savant" / "Savant-100M-Instruct-F16.gguf"
CHAT = ROOT / "HubRelease" / "Savant-100M-Chat" / "Savant-100M-Chat-F16.gguf"
INDEXES = OrderedDict()
LIMIT = threading.BoundedSemaphore(5)
TIMES = deque()
INFO = {}
STATUS = {"model": "savant_sft", "device": "cpu", "loaded": True,
          "chat_available": True, "demo": True}


# Use the project's half precision GGUF files without loading CUDA or PyTorch
def complete(weights, text):
    if "\x00" in text or len(desk_tokenizer.encode(text).ids) > 1952:
        raise ValueError("Shorten the input.")
    args = [str(EXE), "-m", str(weights), "-ngl", "0", "-t", "2", "-tb", "2", "-c", "2048",
            "-n", "96", "--temp", "0", "--no-conversation", "--no-display-prompt",
            "--no-escape", "--no-warmup"]
    if weights == CHAT:
        args.extend(["--repeat-penalty", "1.18"])
    run = subprocess.run(args + ["-p", text], stdin=subprocess.DEVNULL, capture_output=True,
                         timeout=70, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    reply = run.stdout.decode("utf8", errors="replace").split("[end of text]")[0].strip()
    reply = re.split(r"\[(?:endturn|assistant|user|system|bos|pad|endoftext)\]", reply)[0].strip()
    return {"text": reply, "tokens": len(desk_tokenizer.encode(reply).ids)}


class Reader:
    def answer(self, question, passages, quotes, draft):
        result = {}
        if draft:
            while len(passages) > 1 and len(desk_tokenizer.encode(prompt(question, passages)).ids) > 1952:
                passages = passages[:-1]
            answer = complete(INSTRUCT, prompt(question, passages))
            refs = re.findall(r"\[S(\d+)\]", answer["text"])
            answer["references_in_range"] = bool(refs) and all(1 <= int(n) <= len(passages) for n in refs)
            result["draft"] = answer
        return result


# Only send graph coordinates, metrics and the five sample titles to the browser
def public_info():
    data = desk.info()
    result = {k: data[k] for k in ("papers", "gates", "bayes", "retrieval",
                                   "paper_model", "experiments")}
    runs = {}
    for name, rows in data["runs"].items():
        keep = max(1, (len(rows)+249)//250)
        runs[name] = [{k: row[k] for k in ("step", "loss", "targets", "validation_loss")
                       if k in row} for i, row in enumerate(rows)
                      if i % keep == 0 or i == len(rows)-1 or row.get("validation_loss") is not None]
    return {**result, **STATUS, "runs": runs}


# The browser reads the PDF. Only bounded text reaches the indexer
def add_paper(data):
    pages = data.get("pages")
    if not isinstance(pages, list) or not 1 <= len(pages) <= 60:
        raise ValueError("Select a paper with at most 60 pages.")
    if not all(isinstance(p, str) for p in pages) or sum(map(len, pages)) > 110000:
        raise ValueError("Use a shorter paper in the online demo.")
    sections = [(f"Page {i}", re.sub(r"(\w)-\n(\w)", r"\1\2", page))
                for i, page in enumerate(pages, 1) if page.strip()]
    if not sections:
        raise ValueError("Select a text-based PDF. Scanned pages need OCR.")
    title = str(data.get("title") or sections[0][1].strip().splitlines()[0])[:220]
    record = {"title": field(title, "PDF title or first line")}
    author = data.get("author")
    if isinstance(author, str) and author.strip():
        record["authors"] = field(author[:500], "PDF properties")
    if sum(len(desk_tokenizer.encode(text).ids) for _, text in sections) > 28000:
        raise ValueError("This demo supports papers up to 28,000 tokens.")
    paper = desk.Paper(title, sections, record)
    key = secrets.token_urlsafe(32)
    INDEXES[key] = (monotonic(), paper)
    while len(INDEXES) > 6:
        INDEXES.popitem(last=False)
    content = " ".join(c["text"] for c in paper.chunks[:2])
    return {"id": "pdf", "ticket": key, "title": title, "intro": paper.chunks[0]["text"],
            "tokens": paper.tokens, "chunks": len(paper.chunks), "questions": [],
            "semantic": paper.encoder is not None,
            "classes": desk.classify(desk.MODELS, title + " " + content)}


def get_paper(data):
    key = data.get("id")
    if key in desk.DEMO_IDS:
        return desk.library(key)
    if key == "pdf":
        ticket = data.get("ticket")
        saved = INDEXES.get(ticket) if isinstance(ticket, str) else None
        if saved and monotonic() - saved[0] < 1200:
            return saved[1]
    raise ValueError("Please reopen this paper. Demo uploads expire after 20 minutes.")


def respond(path, data):
    now = monotonic()
    while INDEXES and now - next(iter(INDEXES.values()))[0] > 1200:
        INDEXES.popitem(last=False)
    if path == "/api/paper":
        if data.get("id") not in desk.DEMO_IDS:
            raise ValueError("Choose a sample paper.")
        return desk.describe(data["id"])
    if path == "/api/document":
        return add_paper(data)
    q = data.get("question")
    if not isinstance(q, str) or not q.strip() or len(q) > 1000:
        raise ValueError("Enter up to 1,000 characters.")
    if path == "/api/chat":
        history = data.get("history", [])
        if not isinstance(history, list) or len(history) > 4 or any(
                not isinstance(pair, list) or len(pair) != 2 or
                any(not isinstance(t, str) or len(t) > 2000 for t in pair)
                for pair in history):
            raise ValueError("Invalid history")
        ids = chat_prompt(desk_tokenizer, q, history, 1952)
        return complete(CHAT, desk_tokenizer.decode(ids, skip_special_tokens=False))
    if path == "/api/ask":
        draft = data.get("draft") is True
        paper = get_paper(data)
        return answer_paper(paper, q, Reader(), draft=draft)
    raise ValueError("Unknown request.")


class Demo(desk.Handler):
    server_version = "Savant"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, *args):
        pass

    def do_GET(self):
        files = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                 "/app.js": ("app.js", "text/javascript"), "/read-pdf.js": ("read-pdf.js", "text/javascript")}
        if self.path in files:
            name, mime = files[self.path]
            return self.reply((desk.FRONTEND/name).read_bytes(), content_type=mime)
        if self.path in ("/pdf.min.mjs", "/pdf.worker.min.mjs", "/LICENSE"):
            item = ASSETS / self.path[1:]
            if item.is_file():
                mime = "text/plain" if item.name == "LICENSE" else "text/javascript"
                return self.reply(item.read_bytes(), content_type=mime)
        if self.path == "/api/info":
            return self.reply(INFO)
        if self.path == "/api/health":
            return self.reply({"app": "Savant Demo"})
        if self.path == "/api/model":
            return self.reply(STATUS)
        self.reply({"error": "Unavailable"}, 404)

    def do_POST(self):
        if self.path not in ("/api/paper", "/api/ask", "/api/chat", "/api/document"):
            return self.reply({"error": "Unavailable"}, 404)
        host = self.headers.get("Host", "")
        if self.headers.get("Origin") not in ("https://" + host, "http://127.0.0.1:8801"):
            return self.reply({"error": "Open the demo link directly."}, 403)
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            return self.reply({"error": "Use a JSON request."}, 415)
        if not LIMIT.acquire(False):
            return self.reply({"error": "The demo is busy. Please retry in a moment."}, 429)
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = 500000 if self.path == "/api/document" else 40000
            if not 0 < size <= limit:
                return self.reply({"error": "Please use a shorter input."}, 413)
            data = json.loads(self.rfile.read(size).decode())
            if not isinstance(data, dict):
                raise ValueError("Expected an object.")
            with desk.LOCK:
                while TIMES and monotonic()-TIMES[0] > 60:
                    TIMES.popleft()
                if len(TIMES) >= 100:
                    return self.reply({"error": "Demo busy. Try again shortly."}, 429)
                TIMES.append(monotonic())
                result = respond(self.path, data)
            self.reply(result)
        except ValueError:
            msg = "Use a text-based PDF up to 60 pages and 28,000 tokens." if self.path == "/api/document" else "Check the question or reopen the paper."
            self.reply({"error": msg}, 400)
        except Exception as exc:
            print("Demo request failed", type(exc).__name__, flush=True)
            self.reply({"error": "Please try again with a shorter message."}, 503)
        finally:
            LIMIT.release()


def start():
    server = desk.DeskServer(("127.0.0.1", 8801), Demo)
    try:
        desk.MODELS = desk.load_classifiers()
        dev = desk.qasper("dev")
        desk.PAPERS = {k: dev[k] for k in desk.DEMO_IDS}
        del dev
        if not all(path.is_file() for path in (EXE, INSTRUCT, CHAT)):
            raise FileNotFoundError("Missing llama.cpp or GGUF files")
        INFO.update(public_info())
        desk.library(desk.DEMO_IDS[0])
        print("Savant demo ready at http://127.0.0.1:8801", flush=True)
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    start()
