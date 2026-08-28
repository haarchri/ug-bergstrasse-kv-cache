import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4: Attention.forward — the innermost call; does the actual QKV work.
# ──────────────────────────────────────────────────────────────────────────────
class Attention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head   = n_head
        self.head_dim = n_embd // n_head
        self.qkv  = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    # Each token asks "what should I pay attention to?" by comparing itself to
    # every earlier token, then collects a weighted mix of their information.
    def forward(self, x):
        B, T, C = x.shape

        # NO KV CACHE: project Q, K, V for ALL T tokens, every single step.
        # Step N has T = prompt + N tokens → we redo K and V for tokens
        # 0..T-2 that we ALREADY computed in the previous step. Pure waste.
        q, k, v = self.qkv(x).split(C, dim=2)   # recomputed each call

        def reshape(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # Attention is also full T×T, not 1×T. Quadratic work per step.
        mask = torch.ones(T, T, device=x.device).triu(1).bool()
        att  = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att  = att.masked_fill(mask, float("-inf"))
        out  = F.softmax(att, dim=-1) @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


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

    def forward(self, x):
        x = x + self.attn(self.ln1(x))            # → enters STEP 4 at line 20
        x = x + self.mlp(self.ln2(x))
        return x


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

    # Takes token IDs in (shape [B, T]), returns a score for every word in the
    # vocabulary at each position — the highest score is the model's best guess
    # for the next word.
    def forward(self, idx):
        B, T = idx.shape
        # Embeddings recomputed for the FULL sequence every step too.
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)   # → enters STEP 3 at line 58
        return self.head(self.ln(x))


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: Entry point — generation loop drives the entire inference.
# ──────────────────────────────────────────────────────────────────────────────
def generate(self, input_ids, max_new_tokens):
    idx = input_ids.clone()
    for _ in range(max_new_tokens):
        with torch.no_grad():
            # we pass the ENTIRE growing sequence back in.
            # Step 1: T tokens.   Step 2: T+1.   Step 3: T+2.  …
            # Each call recomputes Q, K, V for every token from scratch.
            # Total work: O(N²) per layer instead of O(N) with a KV cache.
            logits = self(idx)          # → enters STEP 2 at line 79
        next_token = logits[:, -1, :].argmax(-1, keepdim=True)
        idx = torch.cat([idx, next_token], dim=1)   # next iteration sees ids+1
    return idx