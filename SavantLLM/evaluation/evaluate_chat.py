"""Small, repeatable comparison of the old direct mode and the new chat branch."""
import json
import os
from tokenizers import Tokenizer
from evaluation import RESULTS
from model.generator import direct_chat, load_model
from model.paths import CHAT, INSTRUCT, TOKENIZER
from model.Tokens_for_pretraining import digest


# These prompts were chosen before opening the new chat checkpoint
QUERIES = [
    ("Hello! How are you?", []),
    ("What can you help me with?", []),
    ("I have an exam tomorrow. How should I prepare?", []),
    ("What is machine learning?", []),
    ("Explain overfitting in simple words.", []),
    ("What is the capital of France?", []),
    ("My name is Sara. What is my name?", []),
    ("Which colour did I mention?", [["My favourite colour is blue.", "Thanks for telling me."]]),
]


# Keep one model at a time. Both use the same greedy decoding limit in this comparison
def measure(path):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    answers = []
    try:
        for question, history in QUERIES:
            answer = direct_chat(path, tokenizer, question, history, limit=96)
            answers.append(dict(question=question, history=history, **answer))
            print(question, "=>", answer["text"], flush=True)
    finally:
        load_model.cache_clear()
    return {"sha256": digest(path), "answers": answers,
            "empty": sum(not row["text"] for row in answers),
            "echoes": sum(row["question"] == row["text"] for row in answers)}


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if not CHAT.is_file():
        raise FileNotFoundError("Import the chat checkpoint first.")
    # A word-for-word echo is easy to count. Read the other responses to judge quality
    report = {"old_direct": measure(INSTRUCT), "chat": measure(CHAT)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "chat_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
