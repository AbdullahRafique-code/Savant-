"""Use the paper assistant or the pretrained language model from a terminal."""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    from app import use_project_python
    use_project_python()

from model.paths import BASE, INSTRUCT, CHAT, TOKENIZER
from rag.assistant import DEMO_IDS, answer_paper


# Reading the model, paper and device from the command line
def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("instruct", "chat", "base"), default="instruct",
                        help="Ask about a paper, chat without retrieval or complete a text prefix.")
    parser.add_argument("--prompt", "--question", help="Answer once and exit.")
    paper = parser.add_mutually_exclusive_group()
    paper.add_argument("--pdf", type=Path, help="Path to a text-based PDF.")
    paper.add_argument("--paper", type=int, choices=range(1, len(DEMO_IDS)+1),
                       help="Number of the sample paper in the browser library (default 1).")
    parser.add_argument("--rank", action="store_true", help="Let Savant select one quoted sentence.")
    parser.add_argument("--cpu", action="store_true", help="Keep the CLI off the GPU.")
    args = parser.parse_args(argv)
    if args.model != "instruct" and (args.pdf or args.paper or args.rank):
        parser.error("Paper options require paper assistant mode.")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("Please enter a nonempty prompt.")
    return args


# One prompt from the command line or keep asking till /quit
def inputs(args):
    if args.prompt is not None:
        yield args.prompt
        return
    print("Ready. Type /quit to exit and release the model.")
    while True:
        try:
            text = input("\nPrompt> " if args.model == "base" else "\nQuestion> ")
        except EOFError:
            return
        if text.strip().lower() in ("/quit", "/exit", "exit", "quit"):
            return
        if text.strip():
            yield text


# Text completion with the pretrained weights
def run_base(args):
    from tokenizers import Tokenizer
    from model.generator import complete, load_model

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    _, device = load_model(BASE, "pretrain")
    print(f"Base model on {device.type.upper()} · text completion")
    for text in inputs(args):
        print(complete(BASE, tokenizer, text))


# Direct chat only passes recent turns to the model, no paper or search index
def run_chat(args):
    from model.model_session import ModelSession
    session = ModelSession()
    history = []
    try:
        session.load(CHAT if CHAT.is_file() else INSTRUCT)
        print(f"Direct Model Chat on {session.device.upper()} · /clear to start over")
        for question in inputs(args):
            if question.strip().lower() == "/clear":
                history.clear()
                print("Chat cleared.")
                continue
            result = session.chat(question, history)
            print("Savant>", result["text"] or "(empty response)")
            if result["text"]:
                history = (history + [[question, result["text"]]])[-4:]
    finally:
        session.unload()


# Loading one paper + the instruction model for the whole session
def run_assistant(args):
    from model.model_session import ModelSession
    from model.sources import qasper
    from rag.retriever import Paper, pdf_paper, qasper_paper

    if args.pdf:
        paper = Paper(*pdf_paper(args.pdf.read_bytes()))
    else:
        key = DEMO_IDS[(args.paper or 1)-1]
        paper = Paper(*qasper_paper(qasper("dev")[key], key))
    print(f"Paper · {paper.title}", flush=True)
    session = ModelSession()
    try:
        session.load(INSTRUCT)
        print(f"Instruction model on {session.device.upper()} · evidence and draft")
        for question in inputs(args):
            result = answer_paper(paper, question, session, draft=True, rank=args.rank)
            print(("\nPaper details\n" if result.get("metadata") else "\nEvidence\n") + result["answer"])
            for i, hit in enumerate(result["hits"], 1):
                source = hit.get("url") or (f"passage {hit['id']}" if hit.get("id") else "")
                print(f"[S{i}] {hit['section']} {source}".rstrip())
            if "draft" in result:
                print("\nModel draft (verify against the evidence)")
                print(result["draft"]["text"] or "(empty response)")
    finally:
        session.unload()


# Select the device before PyTorch checks for CUDA
def main():
    args = arguments()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    selected = {"base": BASE, "chat": CHAT if CHAT.is_file() else INSTRUCT, "instruct": INSTRUCT}
    print(f"Loading {selected[args.model]}", flush=True)
    try:
        if args.model == "base":
            run_base(args)
        elif args.model == "chat":
            run_chat(args)
        else:
            run_assistant(args)
    except KeyboardInterrupt:
        print("\nSavant closed.")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Savant could not finish. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
