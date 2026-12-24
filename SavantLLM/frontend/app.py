"""Savant's local browser GUI. The server listens only on this computer."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from urllib.request import urlopen
import webbrowser

# Leave CPU time for the rest of the laptop while reading papers
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from assignments_incorporated.assignments import ART, classify, load_classifiers
from evaluation import RESULTS
from model.paths import RUNS, CHAT
from rag.assistant import DEMO_IDS, answer_paper
from rag.retriever import Paper, pdf_paper, qasper_paper
from model.model_session import ModelSession
from model.sources import qasper
from tools.cloud_status import status

FRONTEND = Path(__file__).resolve().parent
ARCHIVE = FRONTEND.parent / "archive" / "runs"
LOCK = threading.Lock()
CACHE = {}
MODELS = {}
SAVANT = ModelSession()
PAPERS = {}


# Reading the saved training and validation losses for the graphs
def metrics():
    runs = {}
    live = RESULTS / "remote_progress.json"
    if live.exists() and not (RUNS/"savant_sft"/"best.pt").exists():
        runs.update(json.loads(live.read_text())["runs"])
    for folder in ("local_base", "local_sft", "rescue_sft", "savant_base", "savant_sft", "savant_chat"):
        path = RUNS/folder/"metrics.jsonl"
        if not path.exists():
            path = ARCHIVE/folder/"metrics.jsonl"
        if path.exists():
            rows = []
            for line in path.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            if rows:
                runs[folder] = rows
    return runs


# Prefer the full instruction checkpoint over the earlier pilot runs
def model_path(chat=False):
    if chat and CHAT.is_file():
        return CHAT
    for folder in ("savant_sft","rescue_sft","local_sft"):
        path = RUNS/folder/"best.pt"
        if not path.is_file():
            path = ARCHIVE/folder/"best.pt"
        if path.is_file():
            return path
    return None


# A checkpoint on disk does not mean the model is loaded in memory
def model_status():
    loaded = SAVANT.loaded
    path = SAVANT.path if loaded else model_path()
    return {"model": path.parent.name if path else None, "loaded": loaded,
            "chat_available": CHAT.is_file(),
            "device": SAVANT.device if loaded else None}


# A second tab can switch the shared worker. Check the task again before inference
def select_checkpoint(chat):
    if SAVANT.loaded and SAVANT.path != model_path(chat):
        SAVANT.load(model_path(chat), cpu=SAVANT.device == "cpu")


# Collecting the paper titles, assignments and evaluation results for the desk
def info():
    with LOCK:
        current = model_status()
    paper_model = model_path()
    model = paper_model.parent.name if paper_model else None
    evaluation = RESULTS/"retrieval.json"
    # The completed demo can run with Google Drive disconnected.
    history = RESULTS/"colab_progress.json"
    if model == "savant_sft" and history.exists():
        cloud = json.loads(history.read_text())
    else:
        cloud = status()
    runs = metrics()
    if (RUNS / "savant_base" / "continuation.json").is_file() or (ARCHIVE / "recovery" / "original.jsonl").is_file():
        if "savant_base" in cloud["runs"]:
            runs["colab_l4"] = cloud["runs"]["savant_base"]
    else:
        runs = {**cloud["runs"], **runs}
    experiments = {}
    held_out = RESULTS/"loss_savant.json"
    if held_out.exists():
        experiments["validation"] = json.loads(held_out.read_text())
    # Report chat and QASPER separately since they use different validation prompts
    initial = CHAT.parent/"baseline.json"
    data = CHAT.parent/"chat_data.json"
    scores = [r for r in runs.get("savant_chat", []) if "validation_loss" in r]
    if CHAT.is_file() and scores and initial.is_file() and data.is_file():
        best = min(scores, key=lambda r: r["validation_loss"])
        splits = json.loads(data.read_text())
        experiments["chat"] = dict(initial=json.loads(initial.read_text())["chat"],
                                   step=best["step"], loss=best["validation_loss"],
                                   train=splits["train"]["examples"], dev=splits["dev"]["examples"])
    if model:
        for name in ("answers", "quotes"):
            report = RESULTS / f"{name}_{model}.json"
            if report.is_file():
                data = json.loads(report.read_text())
                experiments[name] = dict(questions=data["questions"], **data["summary"])
    return {"papers": [{"id": k, "title": p["title"]} for k, p in PAPERS.items()],
            "gates": json.loads((ART/"gates.json").read_text()),
            "bayes": json.loads((ART/"bayes_scores.json").read_text()),
            "retrieval": json.loads(evaluation.read_text()) if evaluation.exists() else None,
            "cloud": cloud.get("updated"), "cloud_error": cloud.get("error"),
            "runs": runs, "paper_model": model, **current,
            "experiments": experiments}


# Index a sample paper once and reuse it for later questions
def library(key):
    if key not in CACHE:
        CACHE[key] = Paper(*qasper_paper(PAPERS[key], key))
    return CACHE[key]


# Paper preview + predictions from the assignment classifiers
def describe(key):
    paper = library(key)
    excerpt = " ".join(c["text"] for c in paper.chunks[:2])
    return {"id": key, "title": paper.title, "tokens": paper.tokens, "chunks": len(paper.chunks),
            "intro": paper.chunks[0]["text"], "classes": classify(MODELS, paper.title+" "+excerpt),
            "semantic": paper.encoder is not None,
            "questions": [q["question"].strip() for q in PAPERS.get(key,{}).get("qas",[])][:3]}


# Both the CLI and the browser use the same retrieval and answer code
def ask(key, question, draft=False, rank=False):
    if draft or rank:
        select_checkpoint(False)
    return answer_paper(library(key), question, SAVANT, draft=draft, rank=rank)


# Windows can let two servers share the same port if address reuse is enabled
class DeskServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"


class Handler(BaseHTTPRequestHandler):
    # Send the correct file type for the page or return a JSON response
    def reply(self, payload, status=200, content_type="application/json"):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    # Only serve the 3 frontend files and the read only API routes
    def do_GET(self):
        files = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                 "/app.js": ("app.js", "text/javascript")}
        if self.path in files:
            name, mime = files[self.path]
            self.reply((FRONTEND/name).read_bytes(), content_type=mime)
        elif self.path == "/api/health":
            # Run in VS Code should find this server even while the model lock is busy
            self.reply({"app": "Savant"})
        elif self.path == "/api/info":
            self.reply(info())
        elif self.path == "/api/model":
            with LOCK:
                current = model_status()
            self.reply(current)
        else:
            self.reply({"error":"Not found"}, 404)

    # Handle the paper, model and question requests one at a time
    def do_POST(self):
        expected = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin", expected) != expected:
            return self.reply({"error":"Local requests only"}, 403)
        try:
            length = int(self.headers.get("Content-Length",0))
            control = self.path in ("/api/model/load", "/api/model/unload")
            if not 0 <= length <= 25*1024*1024 or (not length and not control):
                raise ValueError("Upload limit is 25 MB.")
            raw = self.rfile.read(length)
            with LOCK:
                if control:
                    if self.path == "/api/model/load":
                        options = json.loads(raw or b"{}")
                        SAVANT.load(model_path(options.get("chat") is True), cpu=options.get("cpu") is True)
                    else:
                        SAVANT.unload()
                    result = model_status()
                elif self.path == "/api/pdf":
                    CACHE["pdf"] = Paper(*pdf_paper(raw))
                    result = describe("pdf")
                elif self.path == "/api/chat":
                    # No paper id, retrieval or citations in direct mode
                    data = json.loads(raw)
                    select_checkpoint(True)
                    result = SAVANT.chat(data["question"], data.get("history", []))
                elif self.path == "/api/paper":
                    result = describe(json.loads(raw)["id"])
                elif self.path == "/api/ask":
                    data = json.loads(raw)
                    result = ask(data["id"], data["question"], data.get("draft", False),
                                 data.get("rank", False))
                else:
                    return self.reply({"error":"Not found"},404)
            self.reply(result)
        except Exception as exc:
            self.reply({"error":str(exc) or "Could not read that paper."}, 400)


# Start the local desk with the sample papers and classifiers
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--chat", action="store_true", help="Open the direct chat tab")
    args = p.parse_args()
    start_page = "/#chat" if args.chat else "/"
    # Pressing Run again in VS Code should reopen the same desk
    url = f"http://127.0.0.1:{args.port}"
    try:
        with urlopen(url + "/api/health", timeout=3) as response:
            status = json.load(response)
        if status == {"app": "Savant"}:
            print(f"Savant is already running at {url}")
            if not args.no_browser:
                webbrowser.open(url + start_page)
            return
    except (OSError, ValueError):
        pass
    global MODELS, PAPERS
    MODELS = load_classifiers()
    dev = qasper("dev")
    PAPERS = {k:dev[k] for k in DEMO_IDS}
    server = DeskServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Savant is available at {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url + start_page)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        with LOCK:
            SAVANT.unload()


if __name__ == "__main__":
    main()
