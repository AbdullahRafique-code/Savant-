---
library_name: transformers
pipeline_tag: text-generation
language:
- en
tags:
- gpt2
- question-answering
- research
- gguf
datasets:
- HuggingFaceFW/fineweb
- wikimedia/wikipedia
- common-pile/arxiv_papers_filtered
- allenai/qasper
---

# Savant 100M Instruct

Savant is an English decoder trained from scratch for a university project. Give it a short question and numbered passages from a research paper. The model drafts an answer with source numbers. Always check the cited sentences. The model can omit evidence, repeat words, mix up names or decline to answer.

## Run in Python

Install PyTorch, Transformers 4.57.6 and safetensors. Run the following code in the downloaded model folder, or replace `"."` with the repository ID after upload.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

folder = "."
tokenizer = AutoTokenizer.from_pretrained(folder)
model = AutoModelForCausalLM.from_pretrained(folder).eval()
messages = [
    {"role": "system", "content": "[S1] We train and evaluate our model on the SQuAD dataset."},
    {"role": "user", "content": "Which dataset was used?"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
answer = output[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True))
```

The expected answer for this example is `SQuAD dataset [S1]`. Use one system message containing the passages, one per line starting with `[S1]`, `[S2]` and so on. Follow it with one user question. The template inserts the instruction and role tokens. Keep the full prompt and answer within 2,048 tokens. This is a single-turn task. Paper retrieval, PDF reading and the university assignment classifiers are separate parts of the local Savant application.

## Files

* `model.safetensors` contains the selected instruction checkpoint in FP32, converted to the standard GPT-2 layout. The three bias-free attention projections are combined with zero biases for compatibility. The language model head shares the token embeddings.
* `tokenizer.json`, `tokenizer_config.json` and `config.json` supply the original byte-level BPE tokenizer, template and model configuration.
* `Savant-100M-Instruct-F16.gguf` is a standalone half-precision export for llama.cpp. Use the same formatted prompt. Small numeric differences can change the generated answer.

## Training and evaluation

The original PyTorch model has 99,962,880 trainable parameters, 11 blocks, 12 attention heads, width 768, 3,072 hidden units per feed-forward layer and learned position embeddings. The vocabulary has 26,624 entries. The added zero biases in the GPT-2 export account for the difference in reported parameter counts.

The pretraining mix used 60% [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), 20% [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and 20% [Common Pile filtered arXiv](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered) by token count. Of 2.2 billion tokens, 40 million were reserved for validation. After a session interruption, training continued from step 4,500 with a fresh optimizer.

Instruction tuning used 2,081 training examples prepared from [QASPER](https://aclanthology.org/2021.naacl-main.365/) (Dasigi et al., 2021). The loss covered the response and end-of-turn token. The selected checkpoint is step 500 of 522. On the development responses the mean token loss fell from 2.823 to 1.189. These scores measure prediction with the correct preceding tokens supplied.

In the local retrieval pipeline, greedy drafts averaged 0.203 word F1 on 80 answerable development questions. Of these, 28 drafts were empty or abstained. This small development evaluation includes retrieval errors. It does not measure performance on unseen test papers. Use Savant for study and experimentation. Review the original data terms before redistribution.
