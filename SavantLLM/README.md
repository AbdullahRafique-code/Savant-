# Savant · Research paper assistant

Savant pairs a 99,962,880-parameter decoder trained from scratch with retrieval over a selected paper. The pretrained model continues text. The instruction model reads retrieved passages and drafts an answer.

## Start here

**Cloned from GitHub?** [Run the browser version](../README.md) first. The Python launchers below use a local Python environment and separate trained checkpoints. The browser version fetches Q4 models directly.

| To do this | Open this file |
|---|---|
| Use the research desk | [Start Savant.cmd](Start%20Savant.cmd) |
| Open the separate chat model | [Start Chat.cmd](Start%20Chat.cmd) |
| Ask questions in a terminal | [Start CLI.cmd](Start%20CLI.cmd) |
| Run or share the exported model | [GGUF and Hugging Face](docs/EXPORT.md) |
| Prepare for the viva | [Viva notes](docs/VIVA.md) |
| Rehearse the answers aloud | [30 practice questions](docs/Savant%20Viva%20Practice.html) |
| Study the training recipe and results | [Training guide](docs/TRAINING.md) |
| Compare the chat and paper checkpoints | [Chat experiment and limitations](docs/CHAT.md) |
| Check saved models and recovery options | [Checkpoint guide](docs/RECOVERY.md) |

### VS Code

Open the **SavantLLM** folder. Open [app.py](app.py) at the top level and click **Run Python File** for the browser. Open [cli.py](cli.py) and click the same button for a terminal session. On this laptop both launchers use the local `.venv` automatically. If VS Code asks for an interpreter, choose `.venv\Scripts\python.exe`.

Try **What NER models were evaluated?** on the first paper. The source names Stanford NER, spaCy and a recurrent model. The draft sometimes gets the first name wrong. Compare it with the linked passage.

### Browser

Double-click **Start Savant.cmd**. Leave its terminal open. If the server is already running, open [the local desk](http://127.0.0.1:8765/).

1. Choose a sample paper or open a text-based PDF. Scanned pages need OCR first.
2. Ask a question. The default answer shows sentences from the paper with clickable citations.
3. If the laptop slows down, check **Use CPU** before clicking **Load model**. Wait for **Loaded**. **Include model draft** turns on automatically. Ask again. The evidence appears first and the draft follows below it. **Let Savant choose a quote** is optional. A generated answer can be wrong even if its source ID exists.
4. Click **Unload model** to free the language model's memory. Paper search, classifiers, Model lab and Logic gates still work. Closing just the tab leaves the local server running.

The local server keeps the most recent PDF in memory. It binds to this computer only. Use one browser session at a time. Unload before switching between CPU and GPU. If the server is already running, running app.py again opens the same desk. Press Ctrl+C in the original server terminal to stop it.

### Two ways to ask

**Paper Assistant** uses the selected paper. Try **Who is the author?**, **What is the title?** or **When was this paper published?** Savant shows the document record with a source number. These questions work with the language model unloaded. Other questions search the paper for relevant passages. The Evidence panel shows where an answer came from.

For the five samples, [metadata.py](rag/metadata.py) stores bylines and first submission dates from arXiv and publication dates from the proceedings. PDF details come from the file properties, embedded XMP or explicit labels on page one. Some PDFs omit these fields or list the person who exported the file. Check the byline when accuracy matters. A file creation timestamp cannot establish a publication date.

**Direct Model Chat** uses the separate general chat checkpoint when installed. Double-click **Start Chat.cmd**, wait for the [chat page](http://127.0.0.1:8770/#chat) and click **Load model**. Switching between modes replaces the active worker. Each server keeps one decoder in memory. Close other Savant servers to save memory.

Chat sees up to four recent turns. Your paper, search results and citations are excluded. **Clear chat** starts a fresh thread. If the chat checkpoint is missing, the regular desk and CLI fall back to the paper weights with the older question and answer format. The web interface labels that fallback.

### Command line

Open PowerShell in this folder. Run any one example. The first starts an interactive session on the first sample paper. Use **/quit** to exit. A single prompt exits automatically.

```powershell
.\.venv\Scripts\python.exe cli.py
.\.venv\Scripts\python.exe cli.py --model chat --cpu
.\.venv\Scripts\python.exe cli.py --question "What NER models were evaluated?"
.\.venv\Scripts\python.exe cli.py --paper 2 --rank
.\.venv\Scripts\python.exe cli.py --pdf "C:\Papers\example.pdf" --question "Which dataset was used?"
.\.venv\Scripts\python.exe cli.py --model base --prompt "The purpose of machine learning is"
```

The CLI reads the checkpoint directly. It works without the browser server. Use **--cpu** to avoid GPU use. A loaded browser model and a CLI session use separate copies in memory. Unload the browser model first if memory is tight. **--model base** runs plain text completion without paper retrieval.

In **--model chat**, type **/clear** to forget the recent turns and **/quit** to unload. No paper is opened in this mode.

## Where to look

| Folder | Start with | Purpose |
|---|---|---|
| [model](model/) | [modelARC.py](model/modelARC.py), [model_config.py](model/model_config.py) | BAAT-style decoder, attention, transformer blocks and configuration |
| [model](model/) | [train_tokenizer.py](model/train_tokenizer.py), [pre_training.py](model/pre_training.py), [instruction_finetuning.py](model/instruction_finetuning.py) | Tokenizer, preparation, training and instruction examples |
| [model/weights](model/weights/) | savant_base/best.pt and savant_sft/best.pt | Selected base and instruction checkpoints plus metrics and settings |
| [frontend](frontend/) | [index.html](frontend/index.html), [style.css](frontend/style.css), [app.js](frontend/app.js), [app.py](frontend/app.py) | HTML, CSS and vanilla JavaScript served by Python's built-in HTTP server |
| [rag](rag/) | [assistant.py](rag/assistant.py), [retriever.py](rag/retriever.py) | PDF reading, retrieval, evidence and draft selection |
| [assignments_incorporated](assignments_incorporated/) | [assignments.py](assignments_incorporated/assignments.py) | SVM, entropy tree, two Naive Bayes models and A3 logic gates |
| [tests](tests/) | [test_savant.py](tests/test_savant.py) | Repeatable checks, including loading and unloading |
| [evaluation](evaluation/) | [results](evaluation/results/) | Retrieval, answer overlap, validation losses and quote selection |
| [tools](tools/) | [pack_demo.py](tools/pack_demo.py), [notebooks](tools/notebooks/) | Demo packaging, notebook generation, backup and import |
| docs and archive | [Training guide](docs/TRAINING.md) | Documentation and local history. The archive holds past pilots and recovery material. |

The custom tokenizer is **model/tokenizer.json**. Training data lives under **model/data/**. The MiniLM encoder in **rag/minilm/** is for retrieval only. The feature selectors, vectorizers, fitted classifiers and truth-table results are in **assignments_incorporated/artifacts/**.

## Check the setup

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m tools.pack_demo "Savant-demo.zip"
```

The packaging command creates a new private archive with the application, both weights, the sample papers, classifiers, evaluation results, pilot data and project source. Choose a new filename each time. The full corpus, old runs and virtual environment stay outside the archive.

### Restore the prepared demo on another computer

Extract the whole backup, open PowerShell in SavantLLM and install Python 3.12 if necessary. Only use trusted joblib artifacts. Initial package installation needs internet. The demo can run offline afterward.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

The original laptop's virtual environment reuses PyTorch from the ScratchLLM environment. The demo backup contains its own copies of the six original classifier artifacts. A Git checkout alone omits trained assets and local data. Keep the full backup for the presentation. See [training and attribution](docs/TRAINING.md) before redistributing any assets.
