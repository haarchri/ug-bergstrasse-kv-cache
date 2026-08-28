import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4: Attention.forward — the innermost call; does the actual QKV + cache work.
# ──────────────────────────────────────────────────────────────────────────────
# Attention's job (in every layer): enrich each token's representation with
# context from other tokens. After all layers, the last token's vector has
# absorbed the meaning of the entire sentence. It's no longer just "the" —
# it's "the, in the context of the cat sat on the."
class Attention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head   = n_head
        self.head_dim = n_embd // n_head
        self.qkv  = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x, past_kv=None):
        B, T, C = x.shape

        # WITH KV CACHE: during decode, x is just the LAST token (T = 1).
        # We project Q, K, V for that one token only — not the whole sequence.
        q, k, v = self.qkv(x).split(C, dim=2)

        def reshape(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # The expensive part — K and V for all previous tokens — is REUSED,
        # not recomputed. We just append the new token's k,v to the cache.
        if past_kv is not None:                    # append cached K, V
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)          # reuse, don't recompute
            v = torch.cat([past_v, v], dim=2)          # reuse, don't recompute

        # Attention is now 1×S (one new query against all cached keys),
        # not S×S. Linear per step instead of quadratic.
        S    = k.shape[2]
        mask = torch.ones(T, S, device=x.device).triu(S - T + 1).bool()
        att  = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att  = att.masked_fill(mask, float("-inf"))
        out  = F.softmax(att, dim=-1) @ v

        present_kv = (k,v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), present_kv             # hand the grown cache back


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: Block.forward — called per layer inside GPT.forward's loop.
# ──────────────────────────────────────────────────────────────────────────────
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1  = nn.LayerNorm(n_embd)
        self.attn = Attention(n_embd, n_head)
        self.ln2  = nn.LayerNorm(n_embd)
        self.mlp  = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(approximate='tanh'),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x, past_kv=None):
        # Each layer keeps its OWN cache. A 32-layer model = 32 KV tensors
        # per request. This is the state that pins a request to a GPU —
        # and the reason a stateless K8s load balancer hurts so much.
        attn_out, new_kv = self.attn(self.ln1(x), past_kv=past_kv)  # → enters STEP 4 at line 22
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: GPT.forward — called by generate(); embeds tokens, runs all blocks.
# ──────────────────────────────────────────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, vocab, n_embd, n_head, n_layer, block_size):
        super().__init__()
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln   = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    def forward(self, idx, past_key_values=None):
        B, T = idx.shape
        # Position offset comes from the cache length, so the new token
        # gets the correct position even though we only feed in 1 token.
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x   = self.tok(idx) + self.pos(pos)
        new_kvs = []
        for i, block in enumerate(self.blocks):
            past_kv = past_key_values[i] if past_key_values else None
            x, kv   = block(x, past_kv=past_kv)      # → enters STEP 3 at line 69
            new_kvs.append(kv)              # collect updated cache per layer
        # LM head's job: take the final hidden vector and project it against the
        # vocabulary embedding matrix [hidden_dim × vocab_size] — one vector per
        # possible token. This is a similarity search: a dot product between the
        # final hidden state and every token's embedding. Tokens whose embeddings
        # are "similar" to the final hidden state get high logits.
        return self.head(self.ln(x)), new_kvs


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Entry point — generation loop drives the entire inference.
# ──────────────────────────────────────────────────────────────────────────────
def generate(self, input_ids, max_new_tokens):
    idx  = input_ids.clone()
    past = None

    # PREFILL — run the full prompt ONCE to build the initial KV cache.
    # This is the expensive, compute-bound phase (think: GPU lights up).
    with torch.no_grad():
        logits, past = self(idx)                  # → enters STEP 2 at line 91
    next_token = logits[:, -1, :].argmax(-1, keepdim=True)
    idx = torch.cat([idx, next_token], dim=1)

    # DECODE — feed only the NEW token plus the cached past.
    # Memory-bound, tiny per-step compute. This is where 90%+ of latency lives.
    # Same routing decision as prefill, completely different workload profile.
    for _ in range(1, max_new_tokens):
        with torch.no_grad():
            logits, past = self(next_token, past)    # → enters STEP 2 at line 91
        next_token = logits[:, -1, :].argmax(-1, keepdim=True)
        idx = torch.cat([idx, next_token], dim=1)

    return idx