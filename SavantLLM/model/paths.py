"""One set of local paths for the CLI, the desk and training scripts."""
from pathlib import Path

MODEL = Path(__file__).resolve().parent
DATA = MODEL / "data"
TOKENIZER = MODEL / "tokenizer.json"
RUNS = MODEL / "weights"
BASE = RUNS / "savant_base" / "best.pt"
INSTRUCT = RUNS / "savant_sft" / "best.pt"
CHAT = RUNS / "savant_chat" / "best.pt"
