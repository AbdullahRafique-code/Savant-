"""Export the selected Savant instruction checkpoint locally. No Hub requests."""
import argparse
import json
from pathlib import Path
import shutil

import gguf
import torch
from safetensors.torch import save_file

from model.instruction_finetuning import SYSTEM
from model.model_config import SavantConfig
from model.paths import CHAT, INSTRUCT, TOKENIZER
from model.pre_training import load
from model.Tokens_for_pretraining import digest
from model.train_tokenizer import SPECIAL


# One paper per question. The caller supplies numbered passages in the system message
TEMPLATE = (
    "{% if messages|length != 2 or messages[0]['role'] != 'system' or messages[1]['role'] != 'user' %}"
    "{{ raise_exception('Send numbered passages as system and one question as user.') }}{% endif %}"
    "[bos][system]" + SYSTEM + "[endturn]\n"
    "[context]{{ messages[0]['content'] }}[endturn]\n"
    "[user]{{ messages[1]['content'] }}[endturn]\n[assistant]"
)


# A conversation starts with the user. The research template is kept separate
CHAT_TEMPLATE = (
    "[bos]{% for message in messages %}"
    "{% if message['role'] != ('user' if loop.index0 % 2 == 0 else 'assistant') %}"
    "{{ raise_exception('Alternate user and assistant turns, starting with user.') }}{% endif %}"
    "[{{ message['role'] }}]{{ message['content'] | trim }}[endturn]\n"
    "{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
)


# Matching our layer names with Hugging Face and llama.cpp
def tensors(weights, layers):
    yield "wte.weight", "token_embd.weight", weights["tok_emb.weight"]
    yield "wpe.weight", "position_embd.weight", weights["pos_emb.weight"]
    for suffix in ("weight", "bias"):
        yield "ln_f."+suffix, "output_norm."+suffix, weights["lnf."+suffix]

    for i in range(layers):
        src, hf, gg = f"blocks.{i}.", f"h.{i}.", f"blk.{i}."

        # Our Q,K,V are 3 separate linear layers without bias. GPT2 stores them together
        qkv = torch.cat([weights[src + "attn.W_" + name + ".weight"]
                         for name in ("query", "key", "value")])
        yield hf+"attn.c_attn.weight", gg+"attn_qkv.weight", qkv
        yield hf+"attn.c_attn.bias", gg+"attn_qkv.bias", qkv.new_zeros(qkv.size(0))
        for ours, theirs, llama in (
            ("ln1", "ln_1", "attn_norm"),
            ("ln2", "ln_2", "ffn_norm"),
            ("attn.out_proj", "attn.c_proj", "attn_output"),
            ("mlp.layers.0", "mlp.c_fc", "ffn_up"),
            ("mlp.layers.2", "mlp.c_proj", "ffn_down"),
        ):
            for suffix in (".weight", ".bias"):
                yield hf+theirs+suffix, gg+llama+suffix, weights[src+ours+suffix]


# Config and special token ids are read from the same files used in training
def write_hf(folder, cfg, vocab, weights, chat=False):
    config = dict(model_type="gpt2", architectures=["GPT2LMHeadModel"],
                  n_layer=cfg.num_layers, n_head=cfg.num_heads, n_embd=cfg.dim,
                  n_positions=cfg.context_length, n_inner=4*cfg.dim, vocab_size=cfg.vocab_size,
                  layer_norm_epsilon=1e-5, activation_function="gelu_new", tie_word_embeddings=True,
                  bos_token_id=vocab["[bos]"], eos_token_id=vocab["[endturn]"],
                  pad_token_id=vocab["[pad]"], resid_pdrop=cfg.dropout,
                  embd_pdrop=cfg.dropout, attn_pdrop=cfg.dropout)
    tokenizer = dict(tokenizer_class="GPT2TokenizerFast", model_max_length=cfg.context_length,
                     add_prefix_space=False, unk_token="[unk]", bos_token="[bos]",
                     pad_token="[pad]", eos_token="[endturn]", chat_template=CHAT_TEMPLATE if chat else TEMPLATE,
                     additional_special_tokens=[SPECIAL[2], *SPECIAL[4:8]])
    for name, data in (("config", config), ("tokenizer_config", tokenizer)):
        (folder / (name+".json")).write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    shutil.copyfile(TOKENIZER, folder/"tokenizer.json")

    # GPT2 uses Conv1D projections which store the transpose of our Linear weights
    state = {}
    for name, _, tensor in tensors(weights, cfg.num_layers):
        if tensor.ndim == 2 and name.startswith("h."):
            tensor = tensor.T
        state["transformer."+name] = (tensor.half() if chat else tensor.float()).contiguous()
    save_file(state, folder/"model.safetensors", metadata={"format": "pt"})


# Saving the large matrices in FP16, keeping the biases and layer norms in FP32
def write_gguf(path, cfg, bpe, weights, chat=False):
    writer = gguf.GGUFWriter(str(path), "gpt2")
    writer.add_name("Savant 100M Chat" if chat else "Savant 100M Instruct")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_context_length(cfg.context_length)
    writer.add_embedding_length(cfg.dim)
    writer.add_block_count(cfg.num_layers)
    writer.add_head_count(cfg.num_heads)
    writer.add_feed_forward_length(4*cfg.dim)
    writer.add_layer_norm_eps(1e-5)

    # Byte level BPE. Keep the exact order of both the vocab and merges
    vocab = bpe["vocab"]
    tokens = sorted(vocab, key=vocab.get)
    kinds = [gguf.TokenType.CONTROL if token in SPECIAL else gguf.TokenType.NORMAL for token in tokens]
    kinds[vocab["[unk]"]] = gguf.TokenType.UNKNOWN
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(kinds)
    writer.add_token_merges([" ".join(m) if isinstance(m, list) else m for m in bpe["merges"]])
    writer.add_bos_token_id(vocab["[bos]"])
    writer.add_eos_token_id(vocab["[endturn]"])
    writer.add_eot_token_id(vocab["[endturn]"])
    writer.add_pad_token_id(vocab["[pad]"])
    writer.add_unk_token_id(vocab["[unk]"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_chat_template(CHAT_TEMPLATE if chat else TEMPLATE)

    for _, name, tensor in tensors(weights, cfg.num_layers):
        data = tensor.half() if tensor.ndim == 2 else tensor.float()
        writer.add_tensor(name, data.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# Only the selected SFT weights belong in the release, no optimizer or training data
def export(folder, chat=False):
    torch.set_num_threads(1)
    state = load(CHAT if chat else INSTRUCT)
    cfg = SavantConfig(**state["config"])
    bpe = json.loads(TOKENIZER.read_text(encoding="utf8"))["model"]
    if state["stage"] != ("chat" if chat else "sft") or state["tokenizer"] != digest(TOKENIZER):
        raise ValueError("Wrong checkpoint stage or tokenizer")
    if sorted(bpe["vocab"].values()) != list(range(cfg.vocab_size)):
        raise ValueError("Vocabulary size or token ids do not match")
    if not torch.equal(state["model"]["tok_emb.weight"], state["model"]["out.weight"]):
        raise ValueError("Expected tied embeddings")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Pick an empty directory for this export")
    variant = "Chat" if chat else "Instruct"
    write_hf(folder, cfg, bpe["vocab"], state["model"], chat)
    write_gguf(folder/f"Savant-100M-{variant}-F16.gguf", cfg, bpe, state["model"], chat)
    card = "CHAT_CARD.md" if chat else "MODEL_CARD.md"
    shutil.copyfile(Path(__file__).resolve().parents[1]/"docs"/card, folder/"README.md")
    print("Exported step", state["step"], "to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    export(args.folder, args.chat)
