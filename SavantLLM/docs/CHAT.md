# Savant general conversation

## Using the model

Run **Start Chat.cmd** in the main project and click **Load model**. The new launcher opens the browser on port 8770 with CPU selected. If you prefer PowerShell, use the terminal command below from the project root.

```powershell
& ".\Start CLI.cmd" --model chat --cpu
```

**Direct Model Chat** passes the current question and up to four recent exchanges to the general chat checkpoint. **Paper Assistant** uses the QASPER checkpoint for generated drafts and quote selection. Changing modes with a model loaded releases the current worker before opening the other checkpoint. The user's paper and search results stay outside chat prompts.

The original offline team ZIP predates this experiment. It still uses the research model in its direct mode. Keep the original ZIP for the paper demo.

## The two branches

| Role | File | Starting point |
|---|---|---|
| Pretrained decoder | `model/weights/savant_base/best.pt` | Random initialization, selected step 65,919 |
| Research assistant | `model/weights/savant_sft/best.pt` | Pretrained decoder, then QASPER |
| General chat | `model/weights/savant_chat/best.pt` | FP16 copy of the pretrained decoder, then conversational examples |

The Colab archive included a copy of the pretrained weights, tokenizer, code and tokenized chat examples. The paper checkpoint stayed on the laptop. Training loaded the transferred weights into a float32 model and used FP16 mixed precision with gradient scaling on a Tesla T4. We exported the selected chat weights in FP16 for transfer. CPU inference converts them to float32.

## Training data

The source scripts pin the dataset revisions and shard names. We took one training shard from [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) and the everyday conversations subset from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk).

| Training source | Examples |
|---|---:|
| Short Smol-Magpie instructions | 15,488 |
| Everyday conversations | 6,000 |
| OpenHermes examples from the smaller mix | 2,512 |
| Total | 24,000 |

One example pairs a prompt with the next assistant reply. The training set includes 5,999 examples with at least one previous turn. We kept the first eligible records up to the source limits, then shuffled. The data is a small filtered sample of synthetic dialogue and instruction text. It offers no guarantee of factual accuracy or coverage.

The validation split uses 512 examples and 66,196 response tokens from the published test splits. It was used for checkpoint selection. Identical tokenized prefixes were removed across splits. Related questions and partial histories can still overlap. We have no independent test score for chat.

## Training settings

The model keeps its 2,048-position capacity. We limit each prepared example to 384 input positions and each target to 256 tokens including the end-of-turn marker. Only the final assistant reply and marker contribute to cross-entropy. Earlier messages and padding use ignore index −100.

We used AdamW on all trainable parameters with a peak learning rate of 0.00006, 60 warmup updates, cosine decay and gradient clipping at 1.0. A batch contains 24 examples. Each epoch predicts 3,053,671 response tokens in 1,000 updates. Every 250 updates we evaluate the same validation split and retain the lowest loss. The interrupted BF16 pilot was discarded before starting the independent FP16 run.

## Measured results

Colab completed 2,000 updates in about 12 minutes and 37 seconds through the last optimizer step. It predicted 6,107,342 response tokens in two epochs. All 512 validation examples are scored using the reference prefix. The lowest loss occurred at the last update.

| Update | Validation cross-entropy |
|---:|---:|
| Before tuning | 2.8943 |
| 250 | 2.2575 |
| 500 | 2.1587 |
| 750 | 2.1047 |
| 1,000 | 2.0715 |
| 1,250 | 2.0543 |
| 1,500 | 2.0386 |
| 1,750 | 2.0307 |
| 2,000 | 2.0239 |

The validation loss decreased by about 30.1%. The percentage describes the relative change in cross-entropy. We evaluated factual behavior separately. We selected the model on this split.

### Eight live prompts

See [the full replies](../evaluation/results/chat_comparison.json). Both modes ran on CPU with greedy decoding and a maximum of 96 output tokens for this comparison. The old mode used the paper weights and plain question and answer prefix. The new mode used chat weights and conversation markers. This compares the two complete modes. It cannot isolate the effect of changing the weights alone.

| Check | Original direct mode | New chat mode |
|---|---|---|
| Echoing the entire prompt exactly | 2 of 8 | 0 of 8 |
| Greeting | Repeated the greeting | Assumed an unrelated creative writing project |
| Exam preparation | Repeated the question | Gave some advice but repeated itself |
| Following a colour reference | Missed the colour | Mentioned blue, then invented extra context |
| Capital of France | Missed Paris | Also missed Paris |
| Explaining overfitting | Asked an unrelated question | Gave an unrelated writing example |

None of the 16 replies were empty. Five new replies reached the 96-token limit. The new model generally produces longer responses and still gives incorrect answers. Use the cited paper evidence as the main demonstration. A sensible next experiment would add varied first-turn greetings, short direct answers and factual questions. The current training split contains many everyday follow-ups but only one first turn from the everyday subset after exact prompt deduplication.

The original files were checked against their pre-run SHA256 hashes. The imported chat model also passed a CPU forward pass. Use one PyTorch thread for inference on the demonstration PC. Two threads produced non-finite logits in the local import test while one thread repeatedly returned finite logits on the same input.

## Reproducing the experiment

Run these commands from the project root after setting up the development environment. Choose a new data folder for each build. Keep the original pretrained model and tokenizer in their normal locations.

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_chat model\data\chat_run
.\.venv\Scripts\python.exe -m tools.build_chat model\data\chat_run
```

Open the generated notebook in a Colab GPU session and upload the matching ZIP into the Files panel. A rebuilt bundle has its own checksum. Pair the notebook with the ZIP created by the same command. The notebook stops after two epochs or the 35-minute training limit. A soft time limit can produce a partial run, so check the last logged step. The exported archive contains selected inference weights and training logs. The full optimizer checkpoint stays in the Colab runtime.

In a checkout without an installed chat model, import the downloaded result with the SHA256 printed in the notebook. Set `$checksum` to that 64-character string in PowerShell. After import, run the fixed eight-prompt comparison.

```powershell
.\.venv\Scripts\python.exe -m tools.import_chat SavantChat01-result.zip $checksum
.\.venv\Scripts\python.exe -m evaluation.evaluate_chat
```

The importer rejects an existing chat directory, a changed tokenizer, a different pretrained source, non-finite weights or a mismatch between the exported step and validation history. Do not overwrite either original checkpoint to install chat.

## Viva prompt

**Why keep two models?** The paper model learned to rely on supplied evidence and cite it. A conversation often has no document at all. Training the tasks separately prevents the conversation updates from changing the paper model. The tradeoff is extra disk space and a short wait when switching tasks.
