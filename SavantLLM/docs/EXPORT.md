# Using the exported model

The local release is **D:\SavantLLM\Savant-100M-Instruct**. It contains the selected instruction model from step 500. The original base and fine-tuned checkpoints remain in `model/weights/`. No training is required.

## Hugging Face

1. Sign in and [create a model repository](https://huggingface.co/new). Choose a name and visibility.
2. In **Files**, choose **Add file** and **Upload files**. Select the six files inside the release folder. Keep them at the root of the repository. See the [Hub upload guide](https://huggingface.co/docs/hub/en/repositories-getting-started).
3. Check for `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `Savant-100M-Instruct-F16.gguf` and `README.md`. Commit the upload. The README becomes the [model card](MODEL_CARD.md) with the Python example.

Only that folder is for the Hub. The adjacent checksum file is for local verification. Keep the demo archive, training data, local environment and cloud logs private. No distribution license has been selected.

## Try the GGUF on this laptop

Copy the following into PowerShell. The local llama.cpp build uses two CPU threads. This example supplies its own passage. Use the main app for PDF retrieval and the assignment demos.

```powershell
$folder = 'D:\SavantLLM'
$prompt = @'
[bos][system]Use only the passages. Cite each answer with its source number. If evidence is missing, say so.[endturn]
[context][S1] We train and evaluate our model on the SQuAD dataset.[endturn]
[user]Which dataset was used?[endturn]
[assistant]
'@
$prompt = $prompt.Replace("`r`n", "`n")
& "$folder\llama-b13267\llama-completion.exe" -m "$folder\Savant-100M-Instruct\Savant-100M-Instruct-F16.gguf" -ngl 0 -t 2 -c 512 -n 48 --temp 0 --no-conversation -p $prompt
```

The expected output is `SQuAD dataset [S1]`. The GGUF stores large matrices in FP16. It is about 201 MB. The FP32 safetensors file is about 400 MB. Both contain the same learned model in different formats. The desktop app still loads the original PyTorch weights.

## Rebuild and verify

These steps are optional. In a Python environment with the project requirements, install `tools/requirements-export.txt` and run the following from SavantLLM. Choose a new or empty output folder.

```powershell
python -m tools.export_model exports/Savant-100M-Instruct
python -m tools.verify_export exports/Savant-100M-Instruct
```

The verifier checks the prompt template, token IDs, next-token scores and greedy answers against the original checkpoint. The separate llama.cpp example checks GGUF inference. No login or cloud GPU is required.
