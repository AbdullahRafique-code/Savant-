"""Local full-text retrieval and traceable extractive answers."""
from collections import Counter
import math
import re
from pathlib import Path
import numpy as np
import pymupdf
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from tokenizers import Tokenizer
from model.train_tokenizer import TOKENIZER
from model.instruction_finetuning import ABSTAIN
from rag.embeddings import encoder
from rag.metadata import lookup, pdf_record, sample_record

TOKEN = Tokenizer.from_file(str(TOKENIZER))
STOP = ENGLISH_STOP_WORDS | {"paper", "study", "research",
                            "used", "use", "using", "work", "does", "did", "describe",
                            "explain", "according", "report", "reported", "tell", "main"}


# Words used for matching the question with the paper
def terms(text):
    return [w for w in re.findall(r"[\w]+", text.lower()) if len(w)>1 and w not in STOP]


# Extracting the text page by page so the citation keeps its page number
def pdf_paper(raw):
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")
        if doc.page_count > 250:
            raise ValueError("Please select a paper of 250 pages or fewer.")
        sections = []
        for i, page in enumerate(doc):
            text = page.get_text("text", sort=True).strip()
            if text:
                sections.append((f"Page {i+1}", re.sub(r"(\w)-\n(\w)", r"\1\2", text)))
        if not sections:
            raise ValueError("This PDF has no extractable text. Scan OCR is required.")
        record = pdf_record(doc, sections[0])
        title = record.get("title", {}).get("text") or sections[0][1].splitlines()[0]
        return title.strip()[:220], sections, record


# Using the section names supplied with the sample paper
def qasper_paper(paper, key=None):
    sections = [("Abstract", paper["abstract"])]
    for section in paper["full_text"]:
        sections.append((section["section_name"] or "Body", "\n".join(section["paragraphs"])))
    return paper["title"], sections, sample_record(key, paper["title"])


class Paper:
    # Split into overlapping passages and calculate the search features once per paper
    def __init__(self, title, sections, metadata=None, size=320, overlap=48, semantic=True):
        self.title = title
        self.metadata = metadata if metadata is not None else sample_record(None, title)
        self.chunks = []
        self.tokens = 0
        if not 0 <= overlap < size:
            raise ValueError("Invalid overlap")
        for name, text in sections:
            text = " ".join(text.split())
            if not text:
                continue
            ids = TOKEN.encode(text).ids
            self.tokens += len(ids)
            for start in range(0, len(ids), size-overlap):
                passage = TOKEN.decode(ids[start:start+size])
                self.chunks.append({"section": name, "text": passage, "id": len(self.chunks)+1})
                if start+size >= len(ids):
                    break
        if not self.chunks:
            raise ValueError("No text to index")
        texts = [p["section"]+" "+p["text"] for p in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words="english", sublinear_tf=True)
        self.vectors = self.vectorizer.fit_transform(texts)
        self.bags = [Counter(terms(t)) for t in texts]
        self.df = Counter(w for bag in self.bags for w in bag)
        self.lengths = np.array([sum(b.values()) for b in self.bags])
        self.mean_length = max(1, self.lengths.mean())
        self.encoder = encoder() if semantic else None
        self.last_search = None
        if self.encoder:
            self.dense = self.encoder.encode(texts)

    # Top passages using the words in the question + optional MiniLM similarity
    def search(self, question, k=3, semantic=True):
        query = set(terms(question))
        if re.search(r"\b(summarize|summary|overview|summarise)\b", question.lower()):
            return self.chunks[:1]
        if not query and not (self.encoder and semantic and question.strip()):
            return []
        # Combine normalized BM25 term matches with TF-IDF unigram/bigram cosine.
        bm25 = np.zeros(len(self.bags))
        for term in query:
            df = self.df[term]
            idf = math.log(1+(len(self.bags)-df+0.5)/(df+0.5))
            tf = np.array([bag[term] for bag in self.bags])
            bm25 += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75*self.lengths/self.mean_length))
        cosine = (self.vectors @ self.vectorizer.transform([question]).T).toarray().ravel()
        scores = 0.6 * bm25 / max(1e-9, bm25.max()) + 0.4 * cosine / max(1e-9, cosine.max())

        # Combining the word based scores with semantic similarity
        if self.encoder and semantic:
            similarity = self.dense @ self.encoder.encode([question])[0]
            if bm25.max() == 0 and similarity.max() < 0.5:
                return []
            scores = 0.5*scores + 0.5*similarity / max(0.1, similarity.max())
        return [self.chunks[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0.05]

    # The desk asks for evidence first, then reuses it for the draft
    def candidates(self, question, limit=4):
        key = (question, limit)
        if self.last_search is None or self.last_search[0] != key:
            self.last_search = (key, self.rank_sentences(question, limit))
        return self.last_search[1]

    # Score sentences from the retrieved passages and keep the source number with each one
    def rank_sentences(self, question, limit):
        hits = self.search(question)
        if not hits:
            return [], []
        query = set(terms(question))
        summary = bool(re.search(r"\b(summarize|summary|overview|summarise)\b", question.lower()))
        ranked = []
        for i, hit in enumerate(hits, 1):
            for j, sentence in enumerate(re.split(r"(?<=[.?!])\s+", hit["text"])):
                if not 25 <= len(sentence) <= 650:
                    continue
                matched = query.intersection(terms(sentence))
                score = sum(math.log(1 + len(self.chunks)/self.df[w]) for w in matched)
                if j == 0 and sentence[0].islower():
                    continue
                if summary:
                    score = 100-j
                elif not matched or len(matched) < min(2, math.ceil(len(query)*0.35)):
                    continue
                if "source" in query and (" from " in sentence or "http" in sentence):
                    score += 1.25
                ranked.append((score, -i, -j, sentence))
        if self.encoder and ranked and not summary:
            embeddings = self.encoder.encode([question]+[item[-1] for item in ranked])
            similarities = embeddings[1:] @ embeddings[0]
            ranked = [(score + 6*sim, i, j, sent)
                      for (score, i, j, sent), sim in zip(ranked, similarities)]

        # Keep a single copy of a sentence if 2 overlapping chunks contain it
        quotes = {}
        for _, neg_i, _, sentence in sorted(ranked, reverse=True):
            words = set(terms(sentence))
            if any(len(words & set(terms(prev))) / max(1, len(words)) > 0.8 for prev in quotes):
                continue
            quotes.setdefault(sentence, f"{sentence} [S{-neg_i}]")
            if len(quotes) == limit:
                break
        return list(quotes.values()), hits

    # Use the same paper details for the offline answer and the browser
    def details(self, question):
        return lookup(question, self.metadata)

    # Joining the top quoted sentences for an extractive answer
    def answer(self, question):
        details = self.details(question)
        if details:
            return details["answer"], details["hits"]
        quotes, hits = self.candidates(question, limit=2)
        return " ".join(quotes) or ABSTAIN, hits
