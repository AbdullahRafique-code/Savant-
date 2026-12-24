"""Greedy answer generation using the same prompt and tokenizer as SFT."""
from functools import lru_cache
import os
import re
import torch
from model.modelARC import SavantLLM
from model.model_config import SavantConfig
from model.paths import CHAT
from model.chat_format import chat_prompt
from model.instruction_finetuning import plain, prompt
from model.pre_training import load, precision
from model.train_tokenizer import SPECIAL, TOKENIZER
from model.Tokens_for_pretraining import digest


# Comparing the average log probability of each quoted sentence
@torch.inference_mode()
def score_quotes(path, tokenizer, question, passages, quotes):
    """Mean next-token log probability for each complete, cited candidate."""
    if not quotes:
        return []
    model, device = load_model(path)
    prefix = tokenizer.encode(prompt(question, passages)).ids
    endings = [tokenizer.encode(text + "[endturn]").ids for text in quotes]
    length = max(map(len, endings))
    if len(prefix) + length - 1 > model.config.context_length:
        return []
    # Prompt tokens condition the answer but never contribute to the score.
    rows = torch.full((len(quotes), len(prefix) + length), tokenizer.token_to_id("[pad]"),
                      dtype=torch.long)
    rows[:, :len(prefix)] = torch.tensor(prefix)
    labels = torch.full((len(quotes), length), -100, dtype=torch.long)
    for i, ids in enumerate(endings):
        labels[i,:len(ids)] = torch.tensor(ids)
        rows[i,len(prefix):len(prefix)+len(ids)] = labels[i,:len(ids)]
    logits = model(rows[:,:-1].to(device), output_start=len(prefix)-1)
    loss = torch.nn.functional.cross_entropy(logits.float().transpose(1,2),
                                             labels.to(device), reduction="none")
    counts = (labels != -100).sum(1)
    return (-loss.sum(1).cpu() / counts).tolist()


# On Windows CUDA can report available with 0 visible devices after selecting CPU
def inference_device():
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return torch.device("cpu")
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return torch.device("cuda")
    return torch.device("cpu")


# Check the tokenizer and training stage before loading the weights
@lru_cache(maxsize=1)
def load_model(path, stage="sft"):
    state = load(path)
    if state["tokenizer"] != digest(TOKENIZER) or state["stage"] != stage:
        raise ValueError(f"Expected a {stage} checkpoint with this tokenizer")
    device = inference_device()
    torch.set_num_threads(1)
    # Build just the shapes first, otherwise we initialize another 100M parameters before loading
    with torch.device("meta"):
        model = SavantLLM(SavantConfig(**state["config"]))
    model.load_state_dict(state["model"], assign=True)
    model.out.weight = model.tok_emb.weight
    model.to(device, dtype=precision(device))
    model.eval()
    return model, device


# Fit the retrieved passages and leave space for the answer
@torch.inference_mode()
def generate(path, tokenizer, question, passages, limit=96):
    model, device = load_model(path)
    context = list(passages)
    while context:
        ids = tokenizer.encode(prompt(question, context)).ids
        if len(ids)+limit <= model.config.context_length:
            break
        context.pop()
    else:
        raise ValueError("Shorten the question to fit the context window")
    answer = decode(model, device, tokenizer, ids, limit)
    text = tokenizer.decode(answer).strip()
    refs = [int(i) for i in re.findall(r"\[S(\d+)\]", text)]
    valid = bool(refs) and all(1 <= i <= len(context) for i in refs)
    return {"text": text, "references_in_range": valid, "tokens": len(answer)}


# Tokenize the plain prompt and continue it with the base model
@torch.inference_mode()
def complete(path, tokenizer, text, limit=48):
    """Continue a plain prefix with the pretrained model, without retrieval."""
    model, device = load_model(path, "pretrain")
    ids = tokenizer.encode(text).ids
    if not ids or len(ids) + limit > model.config.context_length:
        raise ValueError("Use a nonempty prompt that fits the context with its completion.")
    return tokenizer.decode(ids + decode(model, device, tokenizer, ids, limit))


# Use the same role markers and complete turns that we used in chat training
@torch.inference_mode()
def conversation(path, tokenizer, question, history, limit=128):
    model, device = load_model(path, "chat")
    ids = chat_prompt(tokenizer, question, history, model.config.context_length - limit)
    answer = decode(model, device, tokenizer, ids, limit, chat=True)
    return {"text": tokenizer.decode(answer).strip(), "tokens": len(answer)}


# Older installations without the chat checkpoint can still use the plain Q&A prefix
@torch.inference_mode()
def direct_chat(path, tokenizer, question, history, limit=None):
    if path == CHAT:
        return conversation(path, tokenizer, question, history, 128 if limit is None else limit)
    limit = 72 if limit is None else limit
    model, device = load_model(path)
    text = f"Question: {plain(question)}\nAnswer:"
    ids = tokenizer.encode(text).ids
    capacity = model.config.context_length - limit
    if len(ids) > capacity:
        raise ValueError("Shorten the message to fit the model's context window.")

    # Keep complete turns only, starting with the most recent
    for previous, answer in reversed(history[-4:]):
        turn = f"Question: {plain(previous)}\nAnswer: {plain(answer)}\n"
        combined = tokenizer.encode(turn + text).ids
        if len(combined) > capacity:
            break
        text, ids = turn + text, combined
    output = decode(model, device, tokenizer, ids, limit, chat=True)
    reply = tokenizer.decode(output).strip()
    return {"text": reply, "tokens": len(output)}


# Avoid repeating a phrase by blocking the third token of an already generated trigram
def reduce_repetition(logits, answer):
    seen = list(set(answer))
    scores = logits[seen]
    logits[seen] = torch.where(scores < 0, scores * 1.18, scores / 1.18)
    for i in range(len(answer) - 2):
        if answer[i:i+2] == answer[-2:]:
            logits[answer[i+2]] = -torch.inf


# Greedy decoding (picking the token with the highest logit)
def decode(model, device, tokenizer, ids, limit, chat=False):
    tokens = torch.tensor([ids], device=device)
    # One K,V cache per block. Starting fresh for each question
    cache = [{} for _ in model.blocks]
    markers = SPECIAL if chat else ("[endturn]", "[endoftext]", "[pad]")
    stop = {tokenizer.token_to_id(k) for k in markers}
    answer = []
    for _ in range(limit):
        logits = model(tokens, last_only=True, cache=cache)[0, 0]
        if chat and answer:
            reduce_repetition(logits, answer)
        token = int(logits.argmax())
        if token in stop:
            break
        # Stop before the model starts writing another user's question
        if chat and "\n" in tokenizer.decode([token]):
            break
        answer.append(token)
        # Stop if the model repeats the same 4 tokens 3 times
        if len(answer) >= 12 and answer[-4:] == answer[-8:-4] == answer[-12:-8]:
            break
        tokens = tokens.new_tensor([[token]])
    return answer
