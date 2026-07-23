import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from types import SimpleNamespace


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)"""
    def __init__(self, dim, max_seq_len=512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())

    def forward(self, x):
        seq_len = x.shape[1]
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    # Original cos/sin shape: [seq_len, head_dim]
    # q/k shape: [batch_size, n_heads, seq_len, head_dim]
    # We need cos/sin to be [1, 1, seq_len, head_dim] for proper broadcasting
    cos = cos.unsqueeze(0).unsqueeze(1)
    sin = sin.unsqueeze(0).unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class SwiGLU(nn.Module):
    """SwiGLU activation function with optional dropout"""
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

    def forward(self, x):
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE"""
    def __init__(self, dim, n_heads, max_seq_len=512, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)

        # Dropouts
        self.attn_dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()
        self.resid_dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

        # Causal mask
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer('mask', mask)

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(x)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:T, :T], float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MoA(nn.Module):
    """Mixture of Adapters"""
    def __init__(self, dim, num_experts=4, reduction_factor=4, dropout=0.0):
        super().__init__()
        self.num_experts = num_experts
        bottleneck_dim = dim // reduction_factor
        
        self.router = nn.Linear(dim, num_experts, bias=False)
        
        self.experts = nn.ModuleList([
            SwiGLU(dim, bottleneck_dim, dropout=dropout)
            for _ in range(num_experts)
        ])
        
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x):
        router_logits = self.router(x)
        routing_weights = F.softmax(router_logits, dim=-1)
        
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            expert_out = self.dropout(expert(x))
            out = out + routing_weights[..., i:i+1] * expert_out
            
        return out


class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm"""
    def __init__(self, dim, n_heads, mlp_ratio=4, max_seq_len=512, dropout=0.0,
                 use_task_adapter=False, adapter_dropout=0.0,
                 num_experts=4, reduction_factor=4):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, max_seq_len, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, dim * mlp_ratio, dropout=dropout)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()
        
        if use_task_adapter:
            self.moa = MoA(dim, num_experts=num_experts, reduction_factor=reduction_factor,
                           dropout=adapter_dropout)
            self.s_adapter = nn.Parameter(torch.zeros(1))
        else:
            self.moa = None

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        if self.moa is not None:
            x = x + self.s_adapter * self.moa(x)
        return x


# ============================================================================
# Tiny Recursive Model
# ============================================================================

class TinyRecursiveNetwork(nn.Module):
    """
    The core tiny network used in TRM.
    Only 2 layers as per the paper's finding that smaller is better.
    """
    def __init__(self, dim, n_heads=8, n_layers=2, mlp_ratio=4, max_seq_len=512,
                 dropout=0.0, use_task_adapter=False, adapter_dropout=0.0,
                 num_experts=4, reduction_factor=4):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                dim, n_heads, mlp_ratio, max_seq_len, dropout=dropout,
                use_task_adapter=(use_task_adapter and (i % 2 == 0)),
                adapter_dropout=adapter_dropout,
                num_experts=num_experts,
                reduction_factor=reduction_factor,
            )
            for i in range(n_layers)
        ])
        self.norm = RMSNorm(dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyRecursiveModel(nn.Module):
    """
    Tiny Recursive Model for Text Generation

    Architecture based on TRM paper:
    - Single tiny 2-layer network
    - Recursive reasoning with latent z and prediction y
    - Deep supervision across multiple improvement steps

    For text generation:
    - x: embedded input sequence (context)
    - y: current token predictions (embedded)
    - z: latent reasoning state

    The model recursively improves its latent z, then updates y.
    """
    def __init__(
        self,
        vocab_size,
        dim=256,
        n_heads=8,
        n_layers=2,
        mlp_ratio=4,
        max_seq_len=256,
        n_latent_recursions=6,  # n in the paper
        n_improvement_cycles=3,  # T in the paper
        dropout=0.0,
        tie_embeddings=False,
        use_checkpoint=False,
        use_task_adapter=False,
        adapter_dropout=0.0,
        use_less_is_more=False,
        num_experts=4,          # MoA: number of adapter experts
        reduction_factor=4,     # MoA: bottleneck = dim // reduction_factor
        halt_loss_weight=0.1,   # weight for halting auxiliary loss
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.n_latent_recursions = n_latent_recursions
        self.n_improvement_cycles = n_improvement_cycles
        self.halt_loss_weight = halt_loss_weight

        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.emb_dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

        # Single tiny network (key insight: one network is better than two)
        self.net = TinyRecursiveNetwork(
            dim, n_heads, n_layers, mlp_ratio, max_seq_len, dropout=dropout,
            use_task_adapter=use_task_adapter, adapter_dropout=adapter_dropout,
            num_experts=num_experts, reduction_factor=reduction_factor,
        )

        # Projection layers for combining x, y, z
        self.combine_xyz = nn.Linear(dim * 3, dim, bias=False)
        self.combine_yz = nn.Linear(dim * 2, dim, bias=False)

        # Output head
        self.output_head = nn.Linear(dim, vocab_size, bias=False)

        # Halting head for ACT (simplified - no Q-learning)
        self.halt_head = nn.Linear(dim, 1, bias=False)

        # Learnable initial z state; y is initialized from input embeddings (see forward)
        self.z_init = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # [v8 FIX 2] Task-type embedding: lets model distinguish completion vs classification
        # 0 = classification, 1 = completion (NER / ConvFinQA)
        self.task_type_emb = nn.Embedding(2, dim)

        self.tie_embeddings = tie_embeddings
        self.use_checkpoint = use_checkpoint

        self._init_weights()

        # Optionally tie embedding and output weights (helps sample efficiency)
        if self.tie_embeddings:
            try:
                self.output_head.weight = self.token_emb.weight
            except Exception:
                pass

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_embeddings(self, input_ids):
        """Get token + position embeddings"""
        B, T = input_ids.shape
        input_ids = input_ids.clamp(0, self.vocab_size - 1)
        T = min(T, self.max_seq_len)
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        return self.emb_dropout(self.token_emb(input_ids[:, :T]) + self.pos_emb(pos))

    def latent_recursion(self, x, y, z):
        """
        Single recursion cycle:
        1. Update z n times given (x, y, z)
        2. Update y once given (y, z)
        """
        import torch.utils.checkpoint as checkpoint

        # Latent reasoning: update z n times
        for _ in range(self.n_latent_recursions):
            combined = self.combine_xyz(torch.cat([x, y, z], dim=-1))
            if self.use_checkpoint and combined.requires_grad:
                z = checkpoint.checkpoint(self.net, combined, use_reentrant=False)
            else:
                z = self.net(combined)

        # Refine prediction: update y given (y, z)
        combined_yz = self.combine_yz(torch.cat([y, z], dim=-1))
        if self.use_checkpoint and combined_yz.requires_grad:
            y = checkpoint.checkpoint(self.net, combined_yz, use_reentrant=False)
        else:
            y = self.net(combined_yz)

        return y, z

    def deep_recursion(self, x, y, z, use_grad=True):
        """
        Deep recursion with T improvement cycles.
        [v8 FIX 1] Do NOT detach y before output_head — this was breaking gradient
        flow through the full reasoning chain for NER/ConvFinQA generation.
        """
        if not use_grad:
            with torch.no_grad():
                for _ in range(self.n_improvement_cycles):
                    y, z = self.latent_recursion(x, y, z)
            return y.detach(), z.detach()

        # All cycles WITH gradients
        for _ in range(self.n_improvement_cycles):
            y, z = self.latent_recursion(x, y, z)

        # [v8 FIX 1] Keep y attached; only z is detached for the next supervision step
        return y, z.detach(), self.output_head(y), self.halt_head(y.mean(dim=1))

    def forward(self, input_ids, attention_mask=None, targets=None, n_supervision_steps=4,
                task_type_id=0, halt_loss_weight=0.1, **kwargs):
        """
        Forward pass with deep supervision.

        Args:
            input_ids: [B, T] input token IDs
            attention_mask: optional [B, T] attention mask
            targets: [B, T] target token IDs (for training)
            n_supervision_steps: number of deep supervision steps
            task_type_id: int, 0=classification, 1=completion (NER/ConvFinQA)
        """
        B, T = input_ids.shape
        T = min(T, self.max_seq_len)
        input_ids = input_ids[:, :T].clamp(0, self.vocab_size - 1)

        x = self.get_embeddings(input_ids)
        if attention_mask is not None:
            attention_mask = attention_mask[:, :T].unsqueeze(-1).to(dtype=x.dtype, device=x.device)
            x = x * attention_mask

        # [v8 FIX 2] Add task-type signal to x so the shared network knows the output format
        task_emb = self.task_type_emb(
            torch.tensor(task_type_id, device=x.device)
        ).to(dtype=x.dtype)  # [dim]
        x = x + task_emb.unsqueeze(0).unsqueeze(0)  # broadcast to [B, T, dim]

        # [v8 FIX 3] Initialize y from x (positional context) instead of a scalar param.
        # This is crucial for NER/ConvFinQA: the model needs position info from the
        # start to generate structured (entity list / numeric) output.
        y = x.clone()
        z = self.z_init.expand(B, T, -1).clone().to(dtype=x.dtype, device=x.device)

        if targets is None:
            y, z = self.deep_recursion(x, y, z, use_grad=False)
            return SimpleNamespace(logits=self.output_head(y))

        targets = targets[:, :T].clamp(0, self.vocab_size - 1)

        total_loss = 0.0
        for step in range(n_supervision_steps):
            y, z, logits, halt_logit = self.deep_recursion(x, y, z, use_grad=True)

            ce_loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=-100
            )

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                mask = (targets != -100)
                correct = ((preds == targets) & mask).float().sum() / mask.float().sum().clamp(min=1)
            halt_loss = F.binary_cross_entropy_with_logits(
                halt_logit.squeeze(-1),
                correct.expand(B)
            )

            total_loss = total_loss + ce_loss + self.halt_loss_weight * halt_loss
            # [v8 FIX 1] y stays attached; detach only for next step's z seeding
            y = y.detach()

        return total_loss / n_supervision_steps

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_length=None,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        pad_token_id=None,
        do_sample=False,
        stopping_criteria=None,
        **kwargs,
    ):
        """Generate text autoregressively with HuggingFace-style args."""
        self.eval()

        if max_length is None:
            max_length = input_ids.shape[1] + max_new_tokens
        max_length = min(max_length, self.max_seq_len)

        for _ in range(max_length - input_ids.shape[1]):
            # Crop to max_seq_len - 1 to leave room for prediction
            idx_cond = input_ids[:, -(self.max_seq_len - 1):]

            # Clamp input ids to valid vocab range
            idx_cond = idx_cond.clamp(0, self.vocab_size - 1)

            # Get predictions
            output = self(idx_cond)
            logits = output.logits if hasattr(output, 'logits') else output
            logits = logits[:, -1, :] / temperature

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            if do_sample:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if stopping_criteria is not None:
                stop = stopping_criteria(input_ids, logits)
                if isinstance(stop, torch.Tensor):
                    if stop.numel() == 1:
                        stop = bool(stop.item())
                    else:
                        stop = stop.all().item()
                if stop:
                    break

        return input_ids
