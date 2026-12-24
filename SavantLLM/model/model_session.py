"""Run Savant in its own process so unloading also releases the CUDA context."""
import multiprocessing as mp
import os


# Load once and wait for questions from the main process
def serve_model(pipe, path, cpu):
    with pipe:
        try:
            # Hide CUDA in this worker only, before importing PyTorch
            if cpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            from model.generator import direct_chat, generate, load_model, score_quotes
            from tokenizers import Tokenizer
            from model.paths import TOKENIZER, CHAT
            tokenizer = Tokenizer.from_file(str(TOKENIZER))
            _, device = load_model(path, "chat") if path == CHAT else load_model(path)
            pipe.send({"device": device.type})
        except Exception as exc:
            pipe.send({"error": f"Could not load Savant. {exc}"})
            return

        while True:
            try:
                mode, question, args = pipe.recv()
            except EOFError:
                return
            try:
                if mode == "chat":
                    pipe.send(direct_chat(path, tokenizer, question, args))
                    continue
                if path == CHAT:
                    raise ValueError("Load the research model for paper answers.")
                passages, quotes, draft = args
                result = {}
                if len(quotes) > 1:
                    scores = score_quotes(path, tokenizer, question, passages, quotes)
                    if scores:
                        result["answer"] = quotes[max(range(len(scores)), key=scores.__getitem__)]
                        result["ranked"] = len(scores)
                if draft and passages:
                    result["draft"] = generate(path, tokenizer, question, passages)
                pipe.send(result)
            except Exception as exc:
                pipe.send({"error": f"Savant could not answer. {exc}"})


class ModelSession:
    """The app serializes load, inference and unload with its request lock."""

    # No model in memory when the desk opens
    def __init__(self):
        self.process = self.pipe = self.path = self.device = None

    # The checkpoint is usable only while its worker is running
    @property
    def loaded(self):
        return self.device is not None and self.process.is_alive()

    # Close the connection and release the worker's CPU and GPU memory
    def unload(self):
        if self.pipe is not None:
            self.pipe.close()  # An idle worker sees EOF and exits.
        if self.process is not None:
            self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.process.close()
        self.process = self.pipe = self.path = self.device = None

    # Wait for the worker to finish loading or answering
    def receive(self):
        if not self.pipe.poll(180):
            self.unload()
            raise RuntimeError("Savant timed out. Load the model again.")
        reply = self.pipe.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    # Use a separate process so unloading also frees the CUDA context
    def load(self, path, cpu=False):
        if path is None:
            raise ValueError("No instruction checkpoint was found.")
        if self.loaded and self.path == path:
            return
        self.unload()
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=serve_model, args=(child, path, cpu), daemon=True)
        try:
            process.start()
        except Exception:
            parent.close()
            raise
        finally:
            child.close()
        self.process, self.pipe = process, parent
        try:
            self.device = self.receive()["device"]
            self.path = path
        except Exception:
            self.unload()
            raise

    # Both modes reuse one copy of the instruction weights
    def request(self, mode, question, args):
        if not self.loaded:
            raise ValueError("Load the model before asking Savant.")
        try:
            self.pipe.send((mode, question, args))
            return self.receive()
        except (EOFError, OSError) as exc:
            self.unload()
            raise RuntimeError("Savant stopped. Load the model again.") from exc

    # Sending the passages, optional quotes and question to the worker
    def answer(self, question, passages, quotes, draft):
        return self.request("paper", question, (passages, quotes, draft))

    # Keep the conversation in the tab or CLI, never in the shared model worker
    def chat(self, question, history):
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            raise ValueError("Enter a message of 1 to 1,000 characters.")
        if not isinstance(history, list) or len(history) > 4 or any(
            not isinstance(pair, list) or len(pair) != 2 or
            any(not isinstance(text, str) or len(text) > 2000 for text in pair)
            for pair in history
        ):
            raise ValueError("Expected up to four recent question and answer pairs.")
        return self.request("chat", question, history)
