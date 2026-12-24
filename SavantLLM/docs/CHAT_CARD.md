---
library_name: transformers
pipeline_tag: text-generation
language:
- en
tags:
- gpt2
- conversational
- gguf
datasets:
- HuggingFaceFW/fineweb
- wikimedia/wikipedia
- common-pile/arxiv_papers_filtered
- HuggingFaceTB/smoltalk
- HuggingFaceTB/smol-smoltalk
---

# Savant 100M Chat

Savant Chat is an experimental English conversational model built for a university machine learning project. It uses a GPT-2-style decoder and a byte-level BPE tokenizer trained from scratch. The [research assistant](https://huggingface.co/Axillary/Savant) and the chat model were fine-tuned independently from the same pretrained checkpoint.

## Quick start

Install PyTorch, Transformers 4.57.6 and safetensors. The repository includes the tokenizer and a template for alternating user and assistant messages.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
repo = "Axillary/Savant-100M-Chat"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).eval()
messages = [{"role": "user", "content": "Can you help me write a short story?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    ids = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                         repetition_penalty=1.18, no_repeat_ngram_size=3)
print(tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

Begin with a user message. Use short, single-line messages and keep the full conversation and generated reply within 2,048 tokens. The FP16 safetensors and GGUF files are alternative formats of the same model.

## Model and training

The original decoder has 99,962,880 trainable parameters, 11 blocks, 12 attention heads, a hidden width of 768 and a vocabulary of 26,624 tokens. The input and output embeddings share weights. The Transformers conversion adds fixed initial zeros for the missing QKV biases.

The pretraining corpus contained 60% FineWeb, 20% Wikipedia and 20% research papers by token count. Of 2.2 billion tokens, 40 million were held out for validation. The chat branch started from an FP16 copy of the pretrained model.

We selected 6,000 everyday conversation examples from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) and 18,000 short instruction examples from [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk). We trained all parameters over two epochs using a Tesla T4. Only the assistant response and end-of-turn token contributed to the loss.

## Evaluation and limitations

Response cross-entropy decreased from 2.894 to 2.024 at update 2,000 on 512 validation examples. We used these examples for checkpoint selection and supplied the correct preceding answer tokens during evaluation. This score measures next-token prediction. It cannot establish factual accuracy.

In a small manual comparison the model produced longer replies but sometimes repeated phrases, invented context and missed straightforward factual questions. Use it for experiments and teaching. Verify any claims independently. This chat model has no document retrieval or automatic access to papers. Review the upstream dataset terms before redistributing.
