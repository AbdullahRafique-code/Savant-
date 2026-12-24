# Savant checkpoint guide

## Completed run, December 13, 2026

The RTX 5090 completed pretraining and instruction tuning. The project keeps separate base and instruction checkpoints.

This guide applies to a local training backup. For a fresh checkout, start with the [browser demo](../../README.md).

## Saved models

The commands below use a backup folder named **backup** under the current directory. Substitute the path that contains your own backup.

| File relative to the backup folder | Contents |
|---|---|
| weights/Savant-100M-base-step65919.pt | Selected base model at the final pretraining update |
| weights/Savant-100M-instruct-step500.pt | Selected QASPER model for the app, best sampled loss among 522 updates |
| weights/tokenizer.json | Original 26,624-token English byte-level BPE |
| weights/SHA256SUMS.txt | Checksums for individual weights and metadata |
| savant_results.zip | Both selected weights, settings, tokenizer, corpus manifest, continuation record and per-step metrics |
| train.log | Training output including completion of both stages |
| loss_savant.json | Full held-out evaluation, including each selected model's SHA-256 hash |

The two .pt files are exact copies of model/weights/savant_base/best.pt and model/weights/savant_sft/best.pt. The full archive hash, internal checksums, model hashes, tokenizer, architecture, base-to-SFT association, metrics, finite parameters and short inference tests passed. See README.md for the code and environment needed to use them. The archive is a model export. Each stage's optimizer is separate.

If restoring to a fresh copy of the project, put the matching tokenizer in model/tokenizer.json and run this once. The importer refuses to replace installed models.

```powershell
.\.venv\Scripts\python.exe -m tools.import_results .\backup\savant_results.zip
```

## Training state

The complete, verified optimizer checkpoints in the backup folder are latest-006000.pt, latest-015000.pt, latest-030000.pt and latest-045000.pt. The newest full recovery state is step 45,000. Check its integrity with the command below.

```powershell
.\.venv\Scripts\python.exe -m tools.verify_checkpoint .\backup\latest-045000.pt
```

The 60,000 and final pretraining optimizer transfers were incomplete. Any .range or .part files are fragments. Never load them. We did not retain the SFT optimizer or a separate step-522 model. The selected base and instruction models can run inference and start a new fine-tuning run. An exact optimizer resume from the end of training is unavailable.

The Desktop Colab latest.pt failed checksums. The intact step-4,500 best.pt was used for recovery with a fresh optimizer. The continued run kept the original data order and learning-rate schedule. Do not sum overlapping Colab and Vast token counts.

## For future training

At the observed 5090 speed, the rolling pretraining file was replaced atomically every 1,500 updates, roughly four minutes. A fixed snapshot was created every 15,000 updates, roughly 40 minutes, using a hard link. The interval is measured in updates. Speed varies by GPU. SFT saved every 100 updates and at completion.

A detached trainer with all data on its own disk continues if the laptop disconnects. A backup transfer can fail independently. An error writing a server-side checkpoint can stop the trainer. Leave enough disk space, download immutable snapshots, verify the hashes and confirm the instance has stopped after training. A stopped disk may still incur charges.

