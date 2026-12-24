# Savant viva notes

## A short introduction

Savant combines traditional paper classification, a decoder-only Transformer and retrieval over research papers. We reused BAAT's architecture, trained a byte-level tokenizer on English data and initialized new model weights. When a question is asked, the application retrieves passages from the selected paper. The default mode extracts sentences and shows their sources. The experimental model mode generates a separate response conditioned on the evidence.

## Numbers worth remembering

| Quantity | Value |
|---|---:|
| Unique trainable parameters | 99,962,880 |
| Transformer blocks | 11 |
| Hidden width | 768 |
| Attention heads | 12 |
| Dimensions per head | 64 |
| Feed-forward width | 3,072 |
| Vocabulary | 26,624 |
| Maximum context | 2,048 tokens |
| Encoded corpus | 2.2B tokens including 40M validation |
| Pretraining | 65,919 updates, 2,159,999,997 next-token targets |
| Instruction tuning | 522 updates, 105,910 response targets over two epochs |
| Full-run tokens per optimizer update | 32,768 |
| QASPER training examples after filtering | 2,081 |
| QASPER development examples after filtering | 1,364 |

The corpus contains 1.32B FineWeb tokens, 440M Wikipedia tokens and 440M research-paper tokens. The training split contains 2.16B tokens across three files. Each file starts a new sequence, so each contributes one fewer prediction than tokens. The final optimizer update also masks padding.

## Questions an examiner might ask

**How did you count the parameters?**

For vocabulary V, context T, width d and depth L the count is Vd + Td + L(12d² + 10d) + 2d. The token embedding and output projection share one matrix. The shared matrix is counted once. The attention projections contribute 4d² + d. The MLP contributes 8d² + 5d. The two block LayerNorms contribute 4d.

**What makes attention causal?**

Position i may attend to its own input and earlier positions. It predicts token i+1. We tested this by changing future inputs and checking that earlier logits stayed identical.

**Why keep GPT-2-style blocks?**

We could reuse and test BAAT's pre-normalized residual blocks. A Llama-style comparison would use RMSNorm, rotary positions and gated feed-forward layers. It would need a controlled experiment with comparable training tokens and compute.

**What is the difference between pretraining and instruction tuning?**

Pretraining predicts the next token throughout documents. Instruction tuning conditions the model on the system message, retrieved passages and question. Only assistant tokens and the end-of-turn token contribute to the loss. The label at position start−1 is the first assistant token.

**How does training survive an interruption?**

The latest checkpoint stores the model, optimizer, floating-point scaler, random states and next optimizer step. The step determines the next data window under a fixed seed. A three-step CPU test produced identical weights with and without a simulated interruption.

Our actual recovery used weights only. The first L4 notebook logged 855,244,800 targets. Its surviving best export had 147,456,000 targets. The downloaded optimizer file failed its checksums and mixed different save steps. We loaded the intact weights at update 4,500, continued the original stream on a 5090, reset the Adam moments and warmed up the learning rate over 100 updates. Both runs reached roughly 3.803 validation loss at step 6,000. That comparison is a sanity check. It does not imply the two models are identical. We keep step-numbered snapshots and verify their SHA256 hashes.

**Why use gradient accumulation?**

Eight sequences of 2,048 tokens in each of two microbatches give 32,768 positions per optimizer update. We divide the summed loss by the number of valid targets across both microbatches. This also handles padding and different response lengths correctly.

**How does retrieval work?**

The application groups each paper into overlapping 320-token passages, preserving page or section identifiers. BM25 weights informative matched words. TF-IDF cosine compares word and phrase vectors. A frozen MiniLM encoder supplies a 384-dimensional semantic vector. We score the passages, keep up to three and pass their text to the answer component. Direct vector comparison is sufficient for one paper. The source numbers identify the displayed passages.

**What was measured?**

The base checkpoint at update 65,919 gave a mean cross-entropy of 3.156 over 39,999,997 held-out targets. Its perplexity was exp(3.156) = 23.48. FineWeb, Wikipedia and research-paper losses were 3.544, 3.015 and 2.133. Text in different domains has different predictability, so those values alone do not measure reasoning ability.

For checkpoint selection we scored eight windows per source during pretraining and 48 development examples during instruction tuning. Update 500 gave the best sampled response loss, 1.0835, compared with 1.0844 at update 522. We then evaluated the selected models on all 1,364 filtered QASPER development examples. For the same 31,623 response targets, loss fell from 2.823 before tuning to 1.189 afterward. The model saw the correct answer prefix during this evaluation. A live question requires it to generate each token from its own previous outputs. These development scores include the selection sample.

On 80 eligible questions from a seeded sample of 30 QASPER development papers, lexical retrieval found annotated evidence among three passages for 39 questions. With MiniLM it found evidence for 49. A hit requires at least one matching 12-word evidence span, or the whole annotation for spans of 5–11 words. Shorter spans are excluded. This is a small development-set comparison. It does not evaluate whether generated answers are true or whether every necessary passage was recovered.

**How can we show what the language model does?**

Use the same question three times. Read the extract with the model unloaded. Click **Load model** and ask again to see the draft. Finally enable quote selection. In quote mode, Savant scores up to four exact candidate sentences with their citations. It takes the average log probability of the answer tokens given the prompt and chooses the highest scoring quote. The model can select irrelevant text, but the sentence itself is in the retrieved passage. In draft mode, the model can generate arbitrary text, including incorrect claims. Check both against the source. Click **Unload model** to free the language model's memory and show that paper search still works.

During generation each attention block keeps its previous keys and values. After the first pass only the new token needs to go through the block. Its position starts after the cached tokens. It can attend to every token seen so far. A new question gets a fresh cache. Training still passes the whole sequence through a causal mask.

**What happened with the early model?**

We fine-tuned the recovered 147M-target checkpoint locally for two epochs, scoring 105,910 assistant tokens in 522 updates. It abstained or returned an empty string on 66 of 80 answerable questions, with a mean word F1 of 0.115. The first sentence selected by retrieval matched human evidence in 10 cases. The early model's choice matched in 12, though word F1 dropped from 0.135 to 0.118. This is why the demo keeps both options and distinguishes evidence matching from answer overlap.

**How well did the selected model answer questions?**

We held the retriever and the 80 answerable development questions fixed. Average word F1 rose from 0.115 with the early model to 0.203 with the selected model. The default two-sentence extract scored 0.123. A short answer can score better than a long extract containing the same information. We compare with the highest-overlap reference, strip source tags and score empty replies or abstentions as zero.

The selected model abstained or gave no text in 28 cases, down from 66. Of 80 drafts, 39 used at least one source ID and kept all IDs in range. An in-range ID can still point to the wrong evidence. All ten perfect word-overlap scores were on short yes/no responses. The model can invent terms and repeat phrases. In the Armenian NER demo, a generated draft said WiNER where the cited sentence named Stanford NER. Use this example to explain why the app displays evidence.

**Did the model improve quote selection?**

Selecting one sentence by the retrieval score gave 10 evidence matches out of 80. Using the selected model to score candidates gave 12. Mean answer word F1 was 0.135 for the retriever and 0.129 for the model. A passage may contain the right evidence even when the selected sentence misses it. With such a small difference, we cannot claim one approach is consistently better.

**Where do the assignments fit?**

The saved entropy decision tree and linear SVM use their original vectorizers and selected features. The tree is scikit-learn's entropy-based classifier, an ID3-style exercise. Bernoulli NB uses word presence and Multinomial NB uses counts. The two newly fitted NB pipelines use 8,400 training examples and 3,600 held-out examples. Their test accuracies were 87.28% and 90.28%. SVM and tree results in the GUI are individual predictions. The A3 demonstration uses a separate 4–10–1 MLP for each gate. All 16 combinations were used for fitting, so its 100% score measures fit to the truth table.

**What are the limitations?**

Small models can repeat words, invent facts and cite irrelevant passages. The baseline returns matched sentences, which may be incomplete. Equation extraction and two-column PDF reading can be imperfect. A paper's domain classifier can disagree with another classifier. One retrieval metric does not establish generation quality. Inspect the passage before trusting an answer.

## Demo sequence

Start by switching between **Paper Assistant** and **Direct Model Chat**. BAAT predicts the next token from a text prefix. Savant's [retriever](../rag/retriever.py) is separate from its Transformer. It splits a paper into overlapping passages and ranks them using BM25, TF-IDF and optional MiniLM similarity. The best matching passages supply the evidence for the generated draft.

Direct chat passes only the conversation to the decoder. The first offline team ZIP uses the paper checkpoint for both modes. In the updated project, the dedicated chat checkpoint takes over when installed. The two fine-tuning runs start from the same pretrained model. Changing modes switches which weights are loaded. No gradient update occurs when a user asks a question.

**How does the general chat experiment work?**

We selected 6,000 everyday replies and 18,000 other short instruction replies from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) and [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk). These are examples of a target response given a prompt. Multiple examples can come from the same conversation. We removed identical tokenized prompts across the training and validation sets. Other turns in a conversation can share text. We used 512 examples from the published test splits for checkpoint selection, so report this as validation.

The same 26,624-token vocabulary includes the user, assistant and end-of-turn markers. The 384-position limit for these short training examples reduces padding. The architecture still supports 2,048 positions. We take 24 examples per update. One epoch takes 24,000 ÷ 24 = 1,000 updates. Two epochs predict 6,107,342 response targets. The first number to check during training is validation loss. After training, inspect fresh answers, including a follow-up that depends on a previous turn.

Try **Who is the author?**. This is a lookup in the document record, so it can answer even with the model unloaded. The arXiv submission date and publication date can differ. The sample records include both.

1. Select the first paper and ask which NER models were evaluated. Find Stanford NER, spaCy and a recurrent model in the evidence.
2. Click the citation and show the section. Ask an unrelated question and explain the abstention rule.
3. Show the experimental draft separately. Explain any repetition or missing references.
4. Open Model lab to show measured losses and the retrieval comparison.
5. Open Logic gates. Toggle one input and explain why XOR flips for every changed bit.
