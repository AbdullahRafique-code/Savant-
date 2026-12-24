"""Offline paper details, evidence routing and direct chat checks."""
import unittest
from unittest.mock import Mock, patch

import pymupdf
from tokenizers import Tokenizer

import cli
from model.model_session import ModelSession
from model.paths import TOKENIZER
from model.sources import qasper
from rag.assistant import DEMO_IDS, answer_paper
from rag.metadata import requested_fields, xmp_fields
from rag.retriever import Paper, pdf_paper, qasper_paper, terms


class Modes(unittest.TestCase):
    # Every sample must have a verifiable byline even when the model is unloaded
    def test_authors_and_dates(self):
        dev = qasper("dev")
        for key in DEMO_IDS:
            paper = Paper(*qasper_paper(dev[key], key), semantic=False)
            session = Mock()
            with patch.object(paper, "search", side_effect=AssertionError("No body search needed")):
                for question in ("Who is the author?", "Who wrote this paper?", "List the authors"):
                    result = answer_paper(paper, question, session, draft=True, rank=True)
                    self.assertIn(key, result["hits"][0]["url"])
                    self.assertIn("[S1]", result["answer"])
                    self.assertIn(result["hits"][0]["text"], result["answer"])
                session.answer.assert_not_called()
            self.assertIn(paper.title, paper.answer("What is this paper's title?")[0])
            self.assertNotEqual(paper.answer("When was it published?")[0],
                                paper.answer("When was it submitted?")[0])
        self.assertIn("2020", paper.answer("When was it published?")[0])
        self.assertIn("2019", paper.answer("When was it submitted?")[0])

    # Mentioning an author in a methods question should still retrieve real passages
    def test_question_types(self):
        self.assertEqual(terms("Who is the author?"), ["author"])
        self.assertEqual(requested_fields("Who wrote this paper and when was it published?"),
                         ["authors", "published"])
        self.assertEqual(requested_fields("What did the authors measure?"), [])
        paper = Paper("Results", [("Methods", "The authors measured the accuracy of the classifier.")],
                      semantic=False)
        result = answer_paper(paper, "What did the authors measure?", None)
        self.assertIn("accuracy", result["hits"][0]["text"])
        self.assertNotIn("metadata", result)

    # Never pass empty evidence to the model in paper mode
    def test_missing_evidence(self):
        paper = Paper("Savant", [("Body", "This study evaluates language models.")], semantic=False)
        session = Mock()
        for q in ("Who is the author?", "What is the orbital period of Saturn?"):
            result = answer_paper(paper, q, session, draft=True)
            self.assertEqual(result["hits"], [])
        session.answer.assert_not_called()

    # An exported PDF can have a much later creation date than the research paper
    def test_pdf_fields(self):
        with pymupdf.open() as doc:
            doc.set_metadata({"title": "A Study", "author": "A. Researcher",
                              "creationDate": "D:20260101"})
            page = doc.new_page()
            page.insert_text((60, 60), "A Study\nAbstract\nWe evaluate classifiers.")
            paper = Paper(*pdf_paper(doc.tobytes()), semantic=False)
            self.assertIn("A. Researcher", paper.answer("Who is the author?")[0])
            self.assertIn("A Study", paper.answer("Title?")[0])
            self.assertIn("unavailable", paper.answer("Publication date?")[0])
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((60, 60), "Title: Test Report\nAuthors: J. Lee\nPublished: May 2024\nAbstract")
            paper = Paper(*pdf_paper(doc.tobytes()), semantic=False)
            self.assertIn("J. Lee", paper.answer("Who wrote this?")[0])
            self.assertIn("May 2024", paper.answer("When was it published?")[0])

    # XMP can contain several names and an explicit publication date
    def test_xmp(self):
        data = xmp_fields('<root xmlns:dc="http://purl.org/dc/elements/1.1/" '
                          'xmlns:p="http://prismstandard.org/namespaces/basic/2.0/">'
                          '<dc:creator><li>Ada</li><li>Grace</li></dc:creator>'
                          '<p:publicationDate>2022-01-02</p:publicationDate></root>')
        self.assertEqual(data["authors"]["text"], "Ada, Grace")
        self.assertEqual(data["published"]["text"], "2022-01-02")
        self.assertEqual(xmp_fields("<malformed"), {})

    # Check exactly what the model sees without starting the 100M model
    def test_direct_prompt(self):
        from model.generator import direct_chat
        tok = Tokenizer.from_file(str(TOKENIZER))
        model = Mock()
        model.config.context_length = 128
        with patch("model.generator.load_model", return_value=(model, "cpu")), \
             patch("model.generator.decode", return_value=tok.encode(" An answer").ids) as decode:
            result = direct_chat(None, tok, "What next?", [["Hi", "Hello"]])
            self.assertEqual(result["text"], "An answer")
            text = tok.decode(decode.call_args.args[3], skip_special_tokens=False)
            self.assertEqual(text, "Question: Hi\nAnswer: Hello\nQuestion: What next?\nAnswer:")
            with self.assertRaisesRegex(ValueError, "Shorten"):
                direct_chat(None, tok, "long " * 200, [])

    # CLI direct chat must also skip the paper loader and reject incompatible options
    def test_chat_session(self):
        with self.assertRaisesRegex(ValueError, "Load the model"):
            ModelSession().chat("Hi", [])
        with self.assertRaisesRegex(ValueError, "recent"):
            ModelSession().chat("Hi", [["bad pair"]])
        args = cli.arguments(["--model", "chat", "--prompt", "Hello"])
        with patch("model.model_session.ModelSession") as create, patch("model.sources.qasper") as papers, \
             patch("builtins.print"):
            create.return_value.chat.return_value = {"text": "Hi"}
            cli.run_chat(args)
            papers.assert_not_called()
            create.return_value.chat.assert_called_once_with("Hello", [])
            create.return_value.unload.assert_called_once()
