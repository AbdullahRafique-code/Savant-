# Savant · Research paper assistant

[Open the research desk](https://savant-paper-assistant.vercel.app/) · [Chat with Savant](https://savant-paper-assistant.vercel.app/#chat) · [Download the Q4 models](https://savant-100m-models.vercel.app/)

Savant combines a 99,962,880-parameter English decoder trained from scratch with search over a single paper. The research model reads numbered passages. A separate checkpoint handles conversation. Both share the original GPT-2-style architecture and a 26,624-token byte-level BPE vocabulary.

## Try it

1. Open the research desk and select the first sample paper, **pioNER**.
2. Click **What NER models were evaluated?** The evidence answer quotes the paper. Click a source number to inspect the passage.
3. Check **Generate with Savant** and ask again for the model draft. The first request downloads about 65 MB of weights. Each model runs in your browser using WebAssembly.

Use a current desktop Chromium browser. Text-based PDFs are processed in the browser. Scans need OCR. Generated text can repeat, invent terms or cite a passage that fails to support the claim. Check the evidence.

## Run a fresh checkout

With Git and Python 3 installed, run these commands in a terminal. On Windows you can use `py` in place of `python`.

```sh
git clone https://github.com/AbdullahRafique-code/Savant-.git
cd Savant-
python -m http.server 8000 --bind 127.0.0.1 --directory SavantLLM/web
```

Open [localhost:8000](http://127.0.0.1:8000/). The five sample papers and search work locally. Model downloads need an internet connection. Press Ctrl+C in the terminal to stop the server.

## Which files should I read?

| Component | Source | What it does |
| --- | --- | --- |
| Browser app | [web](SavantLLM/web/) | Runs the two Q4_0 GGUF models, keyword search and PDF text extraction on the visitor's device |
| Python app | [app.py](SavantLLM/app.py) and [cli.py](SavantLLM/cli.py) | Provides the full local research desk and terminal interface with the original checkpoints |
| Retrieval | [retriever.py](SavantLLM/rag/retriever.py) and [assistant.py](SavantLLM/rag/assistant.py) | Combines BM25, TF-IDF and optional MiniLM in Python, selects sentences and prepares evidence for the model |
| Model | [modelARC.py](SavantLLM/model/modelARC.py) and [generator.py](SavantLLM/model/generator.py) | Defines the decoder, tied embeddings and cached generation |
| Training | [Training guide](SavantLLM/docs/TRAINING.md) and [Chat experiment](SavantLLM/docs/CHAT.md) | Covers tokenizer training, pretraining and the two independent fine-tuning runs |
| Assignments | [assignments_incorporated](SavantLLM/assignments_incorporated/) | Compares paper classifiers and demonstrates neural logic gates |

The [Python project guide](SavantLLM/README.md) covers the local setup. The Git checkout excludes the training corpus, optimizer states, private backups and PyTorch checkpoints. The public GGUF files are for inference. Python training and native checkpoint loading use different file formats.

## Results and limitations

On 80 eligible questions from 30 QASPER development papers, the Python lexical retriever found annotated evidence in the top three passages for 39 questions. Adding frozen MiniLM raised that figure to 49. The [evaluation scripts](SavantLLM/evaluation/) measure evidence retrieval and answer overlap separately. Those scores describe the Python experiments. The browser demo uses a simpler keyword ranker and quantized weights.

## Credits

The demo samples are drawn from [QASPER](https://allenai.org/data/qasper). Each sample links back to the original paper. [Data sources and training details](SavantLLM/docs/TRAINING.md) include the pretraining mixture and attribution. The browser uses [wllama 4.0.0](https://www.npmjs.com/package/@wllama/wllama/v/4.0.0) under its [MIT license](SavantLLM/web/wllama-license.txt) and [PDF.js 6.5.438](https://www.npmjs.com/package/pdfjs-dist/v/6.5.438) under its [Apache license](SavantLLM/web/LICENSE). The project code uses the [MIT license](LICENSE).
