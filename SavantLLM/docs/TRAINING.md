# Training, evaluation and reproduction

Run the commands from the SavantLLM root with the project environment active. The live demo already has its trained files.

## December 13 training results

The 99,962,880-parameter model completed 65,919 optimizer updates, covering all 2,159,999,997 training targets. The 5090 continued from the intact Colab export at update 4,500. The full run count includes those first 4,500 updates once. The 5090 pretraining segment took about 2 hours 45 minutes. The two instruction-tuning epochs took about one minute, with 522 updates and 105,910 supervised targets. The selected exports came from base step 65,919 and instruction step 500.

| Evaluation | Targets | Mean loss | Perplexity |
|---|---:|---:|---:|
| Base, all validation sources | 39,999,997 | 3.156 | 23.48 |
| Base, QASPER development responses | 31,623 | 2.823 | 16.82 |
| Fine-tuned, same responses | 31,623 | 1.189 | 3.28 |

These are teacher-forced token scores. Checkpoint selection used smaller samples of these splits. The full report in evaluation/results/loss_savant.json includes checkpoint hashes and per-source results. Reproduce it with `python -m evaluation.evaluate_loss --micro 8` on a suitable GPU with the complete validation files under model/data/full. Lower the batch size on smaller GPUs. Device precision can affect the last digits.

### Answer quality

On the fixed 80-question development sample, hybrid retrieval located matching evidence among the top three passages in 49 cases. Greedy drafts from the selected instruction model scored 0.203 mean best-reference word F1. The early recovery model scored 0.115 and the default two-sentence extract scored 0.123. The selected model left 28 questions empty or declined to answer. All ten perfect-overlap drafts were short yes/no answers. Quote selection matched annotated evidence in 12 cases versus 10 for the retriever's first sentence. Keep generated claims separate from source text and verify citations.

## Local reproduction

Run these commands inside SavantLLM with the project environment active. On Windows the interpreter is .venv/Scripts/python.exe.

```text
python -m model.sources
# For a new tokenizer only. Omit this line when using supplied weights.
python -m model.train_tokenizer
python -m model.Tokens_for_pretraining
python -m model.instruction_finetuning
python -m rag.embeddings
python -m assignments_incorporated.assignments
python -m unittest discover -s tests -v
python -m evaluation.evaluate --papers 30
python -m frontend.app
```

The tokenizer training command deliberately refuses to replace model/tokenizer.json. With the supplied tokenizer, skip that command. The assignment script expects the original arXiv snapshot at ../Datasets/arxiv-metadata-oai-snapshot.json. The MiniLM download is optional for lexical search. It is required for the retrieval comparison.

### Reproduce the local GPU pilot in new run directories

```text
python -m model.pre_training --run check_base --micro 1 --accum 1 --steps 80 --save-every 40 --eval-batches 1 --lr 0.0003
python -m model.pre_training --run check_sft --base model/weights/check_base/best.pt --micro 1 --accum 2 --steps 64 --save-every 32 --eval-batches 8
```

The demonstration pilot used 163,840 next-token targets and 2,988 assistant targets. It tests both training stages. Its generation is frequently repetitive. It cannot support quality claims about the long run.

### Production corpus and training

The desired 2.2 billion tokens include 2.16 billion training tokens and 40 million validation tokens. The 60/20/20 percentages are enforced on encoded tokens separately in each split. A file containing N tokens has N−1 prediction targets. Three source files therefore provide up to 2,159,999,997 targets in one full epoch. Partial final windows use an ignored target value of −100. Each source's last document may be truncated to meet its exact quota. Splits are deterministic. Same-source normalized exact duplicates are filtered. Similar documents across domains or versions can remain.

```text
python -m model.Tokens_for_pretraining --remote --name full --train 2160000000 --val 40000000
python -m model.pre_training --run full_base --data full --micro 8 --accum 2
python -m model.pre_training --run full_sft --base model/weights/full_base/best.pt --micro 4 --accum 2 --epochs 2 --save-every 100
```

These are reproduction commands for a suitable GPU. Do not start another instance of an active job. Use --resume with the same settings and dataset to resume a complete latest.pt checkpoint. The best.pt and final.pt files are inference exports and do not include optimizer state. The live cloud stream and offline loader use different window permutations. Never apply the cursor from one to the other.

### Colab

The self-contained tools/notebooks/Savant_Colab.ipynb contains the training modules and tokenizer bundled by python -m tools.build_notebook. It downloads data inside the runtime and overlaps tokenization with training. It uses 16 sequences per optimizer update, initially 8 per microbatch and 2 accumulation steps. The run is time limited. It switches to SFT before the final download, even when the full training target has not been met. The notebook's safety cutoff releases its temporary runtime after eight hours, which also discards unexported files. Cloud runtime files and the synced notebook are different. An autosaved notebook log is not a copy of the weights.

The downloadable savant_results.zip contains the best model from each stage, settings, tokenizer and logs. Use the following command with the actual download path to check that the two models match and install them. Installation refuses to overwrite existing cloud exports.

```text
python -m tools.import_results path/to/savant_results.zip
```

Refresh the demo after importing. The server chooses the first available instruction export in this order, savant_sft, rescue_sft, then local_sft.

### Replaying the recovery

The first Colab run logged step 26,100. The intact downloaded **best.pt** was from step 4,500, after 147,456,000 predictions. The large **latest.pt** download changed under the reader. Its metadata described step 5,000, while its optimizer tensors contained both 5,500 and 6,000. The ZIP checksums also failed. We kept that file out of training.

The surviving weights, original run settings and log prefix are in archive/runs/recovery. On a GPU machine with the complete packed corpus copied to model/data/full, use the command below in a new run directory. The original run used the shuffled stream in streaming.py. The packed-data option checks the six files before using that same order. The recovery keeps the cosine schedule and data cursor, starts new Adam moments and ramps the learning rate back up over 100 updates.

```text
python -m model.cloud_train --prefix replay --packed-data model/data/full --continue-export archive/runs/recovery/best.pt --minutes 230 --micro 8 --compile --save-every 1500 --snapshot-every 15000
```

This command requires a suitable Linux GPU setup with a compiler and hard links. It creates replay_base and replay_sft. Choose the time limit from measured speed on the assigned GPU. For exact continuation after a later interruption, keep the original run directory, including continuation.json, and a verified latest.pt. Run the same command without --continue-export. The runner detects the optimizer checkpoint. Do not mix the cursor with a different dataset or batch size.

During a run, download **latest-015000.pt** or another numbered snapshot with its own SHA256. Avoid downloading a changing latest.pt directly. For a manual copy on the host, make a hard link under a new name before starting the transfer. The snapshots share storage until the next atomic save. Verify the hash at both ends and run the local check before resuming.

```text
python -m tools.verify_checkpoint path/to/latest-015000.pt
python -m evaluation.evaluate_answers --checkpoint model/weights/savant_sft/best.pt
python -m evaluation.evaluate_quotes model/weights/savant_sft/best.pt
```

python -m tools.backup_run can retrieve numbered snapshots and the final archive from an existing SSH session. It uses the supplied known host file, checks SHA256 and every ZIP entry, and saves progress in evaluation/results/remote_progress.json. It does not provision, stop or pay for a server. Keep the private key out of the project.

The answer check reports best-reference word overlap F1 on the same eligible development questions as the retrieval check. It strips source IDs and gives empty replies or the learned abstention zero overlap. This development metric is sensitive to answer length. It cannot establish factual correctness. The quote experiment compares the top retrieval sentence with the most likely of up to four cited sentences under Savant. Its token scores average the log probability over the candidate and end-of-turn, excluding the prompt.

## Data sources and attribution

- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), using the English 10BT sample.
- [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), English 20231101.
- [Common Pile filtered arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered), publicly licensed scientific full text. The local Cornell arXiv snapshot provides titles and abstracts for the assignment classifiers.
- [QASPER](https://aclanthology.org/2021.naacl-main.365/), Dasigi et al., NAACL 2021. Its train and development paper identifiers are excluded from the arXiv pretraining stream.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a pretrained retrieval encoder. Its tokenizer and weights serve retrieval only. The Savant language model has an independent tokenizer and is trained from random weights.

The source revisions are recorded in model/sources.py and rag/embeddings.py. Check the original license and attribution requirements before redistributing datasets or weights.

