"""The same retrieval and answering steps serve the browser and terminal."""
from model.instruction_finetuning import ABSTAIN

DEMO_IDS = ("1810.08699", "1909.00512", "1909.11687", "1704.06194", "1912.01214")


# First get the cited sentences, then let Savant rank or generate if requested
def answer_paper(paper, question, session, draft=False, rank=False):
    if not question.strip() or len(question) > 1000:
        raise ValueError("Please enter a question of 1 to 1,000 characters.")
    # Author names and dates come straight from the paper record
    details = paper.details(question)
    if details:
        return details
    choices, hits = paper.candidates(question)
    result = {"answer": " ".join(choices[:2]) or ABSTAIN, "hits": hits}
    if hits and (draft or rank):
        passages = [hit["text"] for hit in hits]
        result.update(session.answer(question, passages, choices if rank else [], draft))
    return result
