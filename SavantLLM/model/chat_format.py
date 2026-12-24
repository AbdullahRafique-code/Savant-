"""The same conversation format is used for training and for direct chat."""
from model.instruction_finetuning import plain


# Keep the newest complete turns. Never cut the current question in half
def chat_prompt(tokenizer, question, history, capacity):
    text = f"[user]{plain(question)}[endturn]\n[assistant]"
    ids = tokenizer.encode("[bos]" + text).ids
    if len(ids) > capacity:
        raise ValueError("Shorten the message to fit the context window.")
    for previous, answer in reversed(history[-4:]):
        turn = (f"[user]{plain(previous)}[endturn]\n"
                f"[assistant]{plain(answer)}[endturn]\n")
        combined = tokenizer.encode("[bos]" + turn + text).ids
        if len(combined) > capacity:
            break
        text, ids = turn + text, combined
    return ids
