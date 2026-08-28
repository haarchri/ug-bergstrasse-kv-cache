#!/usr/bin/env python3
import time, argparse, sys, os
import torch

from gpt2_min import GPT as GPTNo
from gpt2_min_kv_cache import GPT as GPTKv


# ── GPT-2 Pretrained Weights ─────────────────────────────────────────────────
# "Weights" are the model's learned parameters — millions of numbers that were
# tuned during training and now encode everything the model knows about
# language. Without them our GPT is just random matrices producing gibberish;
# with them, the exact same code generates coherent text. Here we load the
# weights OpenAI trained for GPT-2 (124M parameters) into our own model.
def load_gpt2_weights(model):
    """Download GPT-2 (124M) weights from HuggingFace and map to our model."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("openai-community/gpt2", "pytorch_model.bin")
    sd_hf = torch.load(path, map_location="cpu", weights_only=True)

    sd = {}
    sd["tok.weight"] = sd_hf["wte.weight"]
    sd["pos.weight"] = sd_hf["wpe.weight"]
    sd["ln.weight"]  = sd_hf["ln_f.weight"]
    sd["ln.bias"]    = sd_hf["ln_f.bias"]
    sd["head.weight"] = sd_hf["wte.weight"]   # weight tying

    n_layer = sum(1 for k in sd_hf if k.endswith(".ln_1.weight"))
    for i in range(n_layer):
        pfx, dst = f"h.{i}", f"blocks.{i}"
        # LayerNorm
        sd[f"{dst}.ln1.weight"] = sd_hf[f"{pfx}.ln_1.weight"]
        sd[f"{dst}.ln1.bias"]   = sd_hf[f"{pfx}.ln_1.bias"]
        sd[f"{dst}.ln2.weight"] = sd_hf[f"{pfx}.ln_2.weight"]
        sd[f"{dst}.ln2.bias"]   = sd_hf[f"{pfx}.ln_2.bias"]
        # Attention — HF Conv1D is [in,out], nn.Linear is [out,in] → transpose
        sd[f"{dst}.attn.qkv.weight"] = sd_hf[f"{pfx}.attn.c_attn.weight"].T
        sd[f"{dst}.attn.qkv.bias"]   = sd_hf[f"{pfx}.attn.c_attn.bias"]
        sd[f"{dst}.attn.proj.weight"] = sd_hf[f"{pfx}.attn.c_proj.weight"].T
        sd[f"{dst}.attn.proj.bias"]   = sd_hf[f"{pfx}.attn.c_proj.bias"]
        # MLP — Sequential index 0 = c_fc, index 2 = c_proj
        sd[f"{dst}.mlp.0.weight"] = sd_hf[f"{pfx}.mlp.c_fc.weight"].T
        sd[f"{dst}.mlp.0.bias"]   = sd_hf[f"{pfx}.mlp.c_fc.bias"]
        sd[f"{dst}.mlp.2.weight"] = sd_hf[f"{pfx}.mlp.c_proj.weight"].T
        sd[f"{dst}.mlp.2.bias"]   = sd_hf[f"{pfx}.mlp.c_proj.bias"]

    model.load_state_dict(sd)
    print(f"  ✓ {sum(p.numel() for p in model.parameters()):,} parameter geladen")
    return model


# ── Tokenizer ────────────────────────────────────────────────────────────────
def get_tok():
    for p in ["tokenizer.json", "tokenizer/tokenizer.json"]:
        if os.path.exists(p):
            try:
                from tokenizers import Tokenizer
                t = Tokenizer.from_file(p)
                return t, "hf"
            except: pass
    return None, "byte"

def enc(tok, tt, text):
    if tt == "hf": return torch.tensor([tok.encode(text).ids])
    return torch.tensor([[b for b in text.encode("utf-8")]])

def dec(tok, tt, ids):
    if not ids: return ""
    if tt == "hf":
        try: return tok.decode(ids)
        except: pass
    try: return bytes([i % 256 for i in ids]).decode("utf-8", "replace")
    except: return "?"


# ── Stream ────────────────────────────────────────────────────────────────────
def stream(m_no, m_kv, input_ids, n_tokens, tok, tt):
    p = input_ids.shape[1]
    ids_no = input_ids.clone()
    ids_kv = input_ids.clone()
    past   = None
    nxt_kv = None

    MS_PER_CHAR = 0.4
    BAR_MAX_W   = 30

    text_no = ""
    text_kv = ""

    print()
    print(f"  {'':>4}  {'ohne kv cache':^32}  {'mit kv cache':^32}")
    print(f"  {'':>4}  {'(wächst → O(T²))':^32}  {'(konstant → O(T))':^32}")
    print(f"  {'-'*4}  {'-'*32}  {'-'*32}")

    for step in range(n_tokens):

        # ── Ohne Cache: volle Sequenz ────────────────────────────────────
        t0 = time.perf_counter()
        with torch.no_grad():
            logits_no = m_no(ids_no)
        t_no = (time.perf_counter() - t0) * 1000
        nxt_no = logits_no[:, -1, :].argmax(-1, keepdim=True)
        ids_no = torch.cat([ids_no, nxt_no], dim=1)

        # ── Mit Cache: 1 Token ────────────────────────────────────────────
        t0 = time.perf_counter()
        with torch.no_grad():
            inp = ids_kv if past is None else nxt_kv
            logits_kv, past = m_kv(inp, past)
        t_kv = (time.perf_counter() - t0) * 1000
        nxt_kv = logits_kv[:, -1, :].argmax(-1, keepdim=True)
        ids_kv = torch.cat([ids_kv, nxt_kv], dim=1)

        # Tokens dekodieren
        tok_no = dec(tok, tt, [nxt_no.item()])
        tok_kv = dec(tok, tt, [nxt_kv.item()])
        text_no += tok_no
        text_kv += tok_kv

        w_no = min(int(t_no / MS_PER_CHAR), BAR_MAX_W)
        w_kv = min(int(t_kv / MS_PER_CHAR), BAR_MAX_W)
        b_no = "█" * w_no + "░" * (BAR_MAX_W - w_no)
        b_kv = "█" * w_kv + "░" * (BAR_MAX_W - w_kv)

        label = " ← prefill" if step == 0 else ""
        print(f"  {step+1:>4}  {t_no:5.1f}ms {b_no}  {t_kv:5.1f}ms {b_kv}{label}")
        sys.stdout.flush()

    print(f"  {'-'*4}  {'-'*32}  {'-'*32}")
    t_no_total = sum(
        (time.perf_counter() - time.perf_counter()) for _ in []
    )

    print()

    print(f"  ohne cache ({len(text_no.split())} wörter):")
    line = text_no.strip()
    while line:
        print(f"    {line[:70]}")
        line = line[70:]

    print()
    print(f"  mit cache ({len(text_kv.split())} wörter):")
    line = text_kv.strip()
    while line:
        print(f"    {line[:70]}")
        line = line[70:]

    print()
    print(f"  (gleicher output weil gleiche gewichte + greedy decoding)")


# ── Stream (no-kv only) ───────────────────────────────────────────────────────
def stream_no_kv(m_no, input_ids, n_tokens, tok, tt):
    ids = input_ids.clone()
    text = ""

    MS_PER_CHAR = 0.4
    BAR_MAX_W   = 30

    print()
    print(f"  {'':>4}  {'ohne kv cache (naive)':^32}")
    print(f"  {'':>4}  {'(wächst → O(T²))':^32}")
    print(f"  {'-'*4}  {'-'*32}")

    for step in range(n_tokens):
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = m_no(ids)
        t_ms = (time.perf_counter() - t0) * 1000
        nxt = logits[:, -1, :].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)

        tok_str = dec(tok, tt, [nxt.item()])
        text += tok_str

        w = min(int(t_ms / MS_PER_CHAR), BAR_MAX_W)
        bar = "█" * w + "░" * (BAR_MAX_W - w)
        print(f"  {step+1:>4}  {t_ms:5.1f}ms {bar}")
        sys.stdout.flush()

    print(f"  {'-'*4}  {'-'*32}")
    print()
    print(f"  output ({len(text.split())} wörter):")
    line = text.strip()
    while line:
        print(f"    {line[:70]}")
        line = line[70:]
    print()


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt",  default="Was ist ein KV Cache und warum ist er wichtig?")
    ap.add_argument("--tokens",  type=int, default=30)
    ap.add_argument("--n-embd",  type=int, default=128)
    ap.add_argument("--n-head",  type=int, default=4)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--no-kv",   action="store_true", help="Only run the naive model (no cache) for demo")
    ap.add_argument("--pretrained", action="store_true", help="Use real GPT-2 weights (downloads ~500MB on first run)")
    args = ap.parse_args()

    # When using pretrained weights, override architecture to match GPT-2
    if args.pretrained:
        args.n_embd  = 768
        args.n_head  = 12
        args.n_layer = 12
        block_size   = 1024
    else:
        block_size = 512

    # encode prompt text into token IDs (the model never sees the raw string)
    tok, tt = get_tok()
    input_ids = enc(tok, tt, args.prompt)
    vocab = tok.get_vocab_size() if tt == "hf" else 256

    print(f"prompt : {args.prompt!r}")
    print(f"tokens : {input_ids.shape[1]} input + {args.tokens} neu generiert")
    torch.manual_seed(42)
    m_no = GPTNo(vocab, args.n_embd, args.n_head, args.n_layer, block_size).eval()

    if args.pretrained:
        load_gpt2_weights(m_no)

    if args.no_kv:
        stream_no_kv(m_no, input_ids, args.tokens, tok, tt)
    else:
        torch.manual_seed(42)
        m_kv = GPTKv(vocab, args.n_embd, args.n_head, args.n_layer, block_size).eval()
        if args.pretrained:
            load_gpt2_weights(m_kv)
        else:
            m_kv.load_state_dict(m_no.state_dict(), strict=False)
        stream(m_no, m_kv, input_ids, args.tokens, tok, tt)

if __name__ == "__main__":
    main()