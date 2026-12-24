"""Small deterministic checks. No cloud account, GPU or network needed."""
import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import pymupdf
import torch
from tokenizers import Tokenizer
from model.dataloaders import InstructionDataset, SavantDataset
from model.modelARC import SavantLLM
from model.model_config import SavantConfig
from model.pre_training import check_archive, evaluate, get_lr, load, save_atomic, snapshot
from rag.retriever import Paper, pdf_paper
from evaluation.evaluate_answers import overlap
from model.sources import DATA, MIX
from model.streaming import LiveDataset
from model.train_tokenizer import TOKENIZER, SPECIAL


class SavantChecks(unittest.TestCase):
    # Reopening the desk should work even when loading the model holds the lock
    def test_reopen_busy_desk(self):
        import threading
        from urllib.request import urlopen
        from frontend import app
        with app.DeskServer(("127.0.0.1", 0), app.Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                with app.LOCK:
                    url = f"http://127.0.0.1:{server.server_port}/api/health"
                    with urlopen(url, timeout=3) as response:
                        self.assertEqual(json.load(response), {"app": "Savant"})
            finally:
                server.shutdown()
                worker.join()

    # Reproduce the Windows case where CUDA is available but the GPU is hidden
    def test_cpu_selection(self):
        from model.generator import inference_device
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
             patch("torch.cuda.is_available") as check:
            self.assertEqual(inference_device().type, "cpu")
            check.assert_not_called()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=0):
            self.assertEqual(inference_device().type, "cpu")

    # Paper search should work without starting PyTorch in a model worker
    def test_unloaded_paper_search(self):
        from frontend import app
        from model.model_session import ModelSession
        session = ModelSession()
        paper = Paper("Savant", [("Methods", "The training set contained 500 papers.")], semantic=False)
        with patch.object(app, "SAVANT", session), patch.dict(app.CACHE, {"demo": paper}):
            self.assertFalse(app.model_status()["loaded"])
            question = "How many papers were in the training set?"
            self.assertIn("500", app.ask("demo", question)["answer"])
            for option in ("rank", "draft"):
                with self.assertRaisesRegex(ValueError, "Load the model"):
                    app.ask("demo", question, **{option: True})
            self.assertIsNone(session.process)
            session.unload()
            session.unload()
            self.assertIsNone(app.model_status()["device"])

    # Repeated clicks should not start another model process
    def test_model_session_lifecycle(self):
        from model.model_session import ModelSession
        session = ModelSession()
        with self.assertRaisesRegex(ValueError, "No instruction checkpoint"):
            session.load(None)
        with patch("model.model_session.mp.get_context") as context:
            ctx = context.return_value
            parent, child = unittest.mock.Mock(), unittest.mock.Mock()
            ctx.Pipe.return_value = parent, child
            proc = ctx.Process.return_value
            proc.is_alive.return_value = True
            parent.recv.return_value = {"device": "cpu"}
            session.load(Path("test.pt"))
            session.load(Path("test.pt"))
            proc.start.assert_called_once()
            self.assertTrue(session.loaded)
            proc.is_alive.return_value = False
            session.unload()
            parent.close.assert_called_once()
            child.close.assert_called_once()
            proc.join.assert_called_once()
            self.assertFalse(session.loaded)
            parent.recv.return_value = {"error": "Bad checkpoint"}
            with self.assertRaisesRegex(RuntimeError, "Bad checkpoint"):
                session.load(Path("broken.pt"))
            self.assertIsNone(session.process)
            self.assertFalse(session.loaded)

    # One CPU thread and a fixed seed for the small tests
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(77)

    # Compare cached decoding with running the whole prompt again at every step
    @torch.inference_mode()
    def test_cached_decoding(self):
        model = SavantLLM(SavantConfig.tiny(80)).eval()
        tokens = torch.randint(80, (2, 14))
        cache = [{} for _ in model.blocks]
        for length in range(7, 15):
            prefix = tokens[:, :length]
            new = prefix if length == 7 else prefix[:, -1:]
            expected = model(prefix, last_only=True)
            actual = model(new, last_only=True, cache=cache)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        with self.assertRaisesRegex(ValueError, "one new token"):
            model(tokens, cache=cache)

    # Checking the parameter count and shared token weights
    def test_size_and_tie(self):
        with torch.device("meta"):
            model = SavantLLM(SavantConfig())
            self.assertIs(model.tok_emb.weight, model.out.weight)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 99_962_880)
            self.assertEqual(list(model(torch.empty(1,2048,dtype=torch.long)).shape),[1,2048,26624])

    # A saved step should stay the same when latest.pt is replaced
    def test_download_never_changes_during_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest = Path(tmp)/"latest.pt"
            save_atomic({"next_step": 500}, latest)
            snapshot(latest, 500)
            fixed = latest.with_name("latest-000500.pt")
            save_atomic({"next_step": 1000}, latest)
            check_archive(fixed)
            self.assertEqual(load(fixed)["next_step"], 500)
            self.assertEqual(load(latest)["next_step"], 1000)
            damaged = bytearray(fixed.read_bytes())
            damaged[damaged.index(b"next_step")] ^= 1
            fixed.write_bytes(damaged)
            with self.assertRaises(ValueError):
                check_archive(fixed)
            check_archive(latest)

    # Changing a future token should not affect earlier predictions
    def test_causality_and_overfit(self):
        cfg = SavantConfig(64,32,2,4,16,0)
        model = SavantLLM(cfg)
        x = torch.arange(16).view(1,-1)
        z = x.clone()
        z[:,8:] += 10
        self.assertTrue(torch.equal(model(x)[:,:8], model(z)[:,:8]))
        torch.testing.assert_close(model(x, output_start=7), model(x)[:,7:])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        for step in range(35):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x).flatten(0,1), (x+1).flatten())
            if not step:
                first = loss.item()
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), first/5)

    # Check the loss calculation on a short validation split
    def test_short_validation(self):
        cfg = SavantConfig(64,32,2,4,16,0)
        model = SavantLLM(cfg)
        class Short:
            # Number of rows in this test split
            def __len__(self):
                return 1

            # Return a small batch for the validation check
            def batch(self,idx,micro):
                x = torch.arange(16).view(1,-1)
                return x,x+1
        values = [evaluate(model,Short(),torch.device("cpu"),torch.float32,1,n) for n in (1,100)]
        self.assertEqual(*values)
        self.assertGreater(get_lr(0,100,0.001),0)
        self.assertAlmostEqual(get_lr(99,100,0.001),0.0001)

    # Checking the trained BPE tokenizer and special tokens
    def test_tokenizer(self):
        t = Tokenizer.from_file(str(TOKENIZER))
        self.assertEqual(t.get_vocab_size(),26624)
        self.assertEqual([t.token_to_id(s) for s in SPECIAL],list(range(9)))
        text = "  Δx = 4\n Urdu اردو, α₂"
        self.assertEqual(t.decode(t.encode(text).ids), text)

    # The last prompt token should predict the first answer token
    def test_sft_shift(self):
        ds = InstructionDataset(DATA/"sft_train.jsonl",2048)
        x,y = ds.batch(0,2)
        row = ds.rows[ds.order[0]]
        start = row["start"]
        self.assertTrue((y[0,:start-1]==-100).all())
        self.assertEqual(y[0,start-1], row["ids"][start])
        self.assertEqual(x[0,start-1],6)
        self.assertEqual(y[0,len(row["ids"])-2],8)

    # Count every next token target once in both data loaders
    def test_all_windows_once(self):
        sizes = {k:v*30000 for k,v in MIX.items()}
        for ds in (LiveDataset(DATA/"pilot",2048,sizes), SavantDataset(DATA/"pilot",2048)):
            total = 0
            for start in range(0,len(ds),16):
                x,y = ds.batch(start,16)
                mask = y[:,1:]!=-100
                self.assertTrue(torch.equal(x[:,1:][mask],y[:,:-1][mask]))
                total += (y!=-100).sum().item()
            self.assertEqual(total,2999997)

    # Check that the answer comes from the uploaded paper
    def test_pdf_and_grounding(self):
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((80,60),"The training corpus contained 12345 English sentences.")
            paper = Paper(*pdf_paper(doc.tobytes()),semantic=False)
        answer,hits = paper.answer("How many English sentences were in the corpus?")
        self.assertIn("12345",answer)
        self.assertIn("[S1]",answer)
        self.assertEqual(hits[0]["section"],"Page 1")
        self.assertFalse(paper.search("Saturn orbital radius"))

    # Verify the quote and the word overlap score
    def test_quote_provenance_and_overlap(self):
        paper = Paper("Corpus", [("Methods", "Corpus size was 600 documents. "
                                 "The corpus contained English news articles.")], semantic=False)
        quotes, hits = paper.candidates("What was in the corpus?")
        self.assertTrue(quotes)
        for quote in quotes:
            sentence, tag = quote.rsplit(" ", 1)
            self.assertIn(sentence, hits[int(tag[2:-1])-1]["text"])
        self.assertEqual(overlap("600 documents. [S1]", "600 documents"), 1)
        self.assertEqual(overlap("600 600", "600"), 2/3)
        self.assertEqual(overlap("", "600"), 0)


if __name__ == "__main__":
    unittest.main()
