"""Test CLI routing without loading the 100M parameters or starting a server."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf

import cli
from model.paths import BASE, INSTRUCT


class CLIContract(unittest.TestCase):
    # Base completion should work without a paper
    def test_plain_completion(self):
        args = cli.arguments(["--model", "base", "--prompt", "Science is"])
        with patch("model.generator.load_model", return_value=(None, SimpleNamespace(type="cpu"))) as load, \
             patch("model.generator.complete", return_value="Science is a process.") as complete, \
             redirect_stdout(StringIO()) as output:
            cli.run_base(args)
        load.assert_called_once_with(BASE, "pretrain")
        self.assertEqual(complete.call_args.args[2], "Science is")
        self.assertIn("Science is a process.", output.getvalue())

    # Paper options only apply to the instruction model
    def test_base_rejects_paper_options(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.arguments(["--model", "base", "--pdf", "example.pdf"])

    # Stop reading questions at the quit command
    def test_interactive_exit(self):
        with patch("builtins.input", side_effect=["", "Which methods?", "/quit"]), redirect_stdout(StringIO()):
            self.assertEqual(list(cli.inputs(cli.arguments([]))), ["Which methods?"])

    # Check the PDF route and make sure the session is unloaded
    def test_pdf_answer_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp)/"short paper.pdf"
            with pymupdf.open() as doc:
                doc.new_page().insert_text((60, 60), "The training set contains 640 English papers.")
                doc.save(str(pdf))
            args = cli.arguments(["--pdf", str(pdf), "--question", "How many papers were in the training set?"])
            with patch("model.model_session.ModelSession") as create, \
                 patch("rag.retriever.encoder", return_value=None), redirect_stdout(StringIO()) as output:
                session = create.return_value
                session.device = "cpu"
                session.answer.return_value = {"draft": {"text": "640 papers [S1]"}}
                cli.run_assistant(args)
            session.load.assert_called_once_with(INSTRUCT)
            session.unload.assert_called_once()
            self.assertIn("Page 1", output.getvalue())
            self.assertIn("640 papers [S1]", output.getvalue())
