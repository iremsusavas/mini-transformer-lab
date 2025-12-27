"""
Mini Transformer (Toy GPT) - Modular implementation
Supports: Pre-LN/Post-LN, LayerNorm/RMSNorm, GELU/SwiGLU, KV cache

This module implements a decoder-only transformer architecture with configurable
components for systematic experimentation. Designed for educational purposes
and architectural ablation studies.
"""
from typing import Optional, Tuple, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).
    
    A simplified normalization that removes mean-centering, used in modern LLMs
    like LLaMA and PaLM. More efficient than LayerNorm while maintaining similar
    normalization properties.
    
    Reference: Zhang & Sennrich (2019) - "Root Mean Square Layer Normalization"
    
    Args:
        dim: Feature dimension
        eps: Small epsilon for numerical stability
    """
    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., dim)
        
        Returns:
            Normalized tensor of same shape
        """
        norm = x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return self.scale * x / (norm + self.eps)


class LayerNorm(nn.Module):
    """
    Standard Layer Normalization.
    
    Original normalization from "Attention Is All You Need" (Vaswani et al., 2017).
    Normalizes across the feature dimension with learnable scale and shift.
    
    Args:
        dim: Feature dimension
        eps: Small epsilon for numerical stability
    """
    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (..., dim)
        
        Returns:
            Normalized tensor of same shape
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class GELUMLP(nn.Module):
    """Standard GELU-based MLP"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class SwiGLU(nn.Module):
    """SwiGLU activation (used in PaLM, LLaMA)"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff)
        self.up = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.down(self.dropout(F.silu(self.gate(x)) * self.up(x)))


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention with optional KV cache for efficient inference.
    
    Implements scaled dot-product attention with support for KV caching to avoid
    recomputing past key-value pairs during autoregressive generation.
    
    Args:
        d_model: Model dimension (must be divisible by n_heads)
        n_heads: Number of attention heads
        dropout: Dropout probability
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None, 
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask of shape (batch_size, 1, seq_len, seq_len)
            kv_cache: Optional tuple of (k_cache, v_cache) for incremental decoding
        
        Returns:
            Tuple of (output, new_cache) where:
            - output: Attention output of shape (batch_size, seq_len, d_model)
            - new_cache: Updated KV cache tuple for next iteration
        """
        B, T, C = x.shape
        H = self.n_heads

        # Project to Q, K, V
        q = self.q_proj(x).view(B, T, H, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        k = self.k_proj(x).view(B, T, H, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        v = self.v_proj(x).view(B, T, H, self.d_k).transpose(1, 2)  # (B, H, T, d_k)

        # KV cache support for efficient autoregressive generation
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            if k_cache is not None:
                k = torch.cat([k_cache, k], dim=2)
                v = torch.cat([v_cache, v], dim=2)
            new_cache = (k, v)
        else:
            new_cache = None

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # (B, H, T, d_k)

        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return out, new_cache


class TransformerBlock(nn.Module):
    """Single transformer block with configurable norm and MLP"""
    def __init__(self, d_model, n_heads, d_ff, norm_type='rms', mlp_type='gelu', 
                 norm_pos='pre', dropout=0.1):
        super().__init__()
        self.norm_pos = norm_pos  # 'pre' or 'post'

        # Norm layers
        if norm_type == 'rms':
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
        elif norm_type == 'layer':
            self.norm1 = LayerNorm(d_model)
            self.norm2 = LayerNorm(d_model)
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        # Attention
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)

        # MLP
        if mlp_type == 'gelu':
            self.mlp = GELUMLP(d_model, d_ff, dropout)
        elif mlp_type == 'swiglu':
            self.mlp = SwiGLU(d_model, d_ff, dropout)
        else:
            raise ValueError(f"Unknown mlp_type: {mlp_type}")

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, kv_cache=None):
        if self.norm_pos == 'pre':
            # Pre-LN: norm before attention/MLP
            attn_out, new_cache = self.attn(self.norm1(x), mask, kv_cache)
            x = x + self.dropout(attn_out)
            x = x + self.dropout(self.mlp(self.norm2(x)))
        else:
            # Post-LN: norm after attention/MLP
            attn_out, new_cache = self.attn(x, mask, kv_cache)
            x = self.norm1(x + self.dropout(attn_out))
            x = self.norm2(x + self.dropout(self.mlp(x)))
        return x, new_cache


class MiniTransformer(nn.Module):
    """
    Decoder-only transformer (GPT-style) with modular architecture components.
    
    Designed for systematic experimentation with different architectural choices:
    - Normalization position (Pre-LN vs Post-LN)
    - Normalization type (LayerNorm vs RMSNorm)
    - MLP type (GELU vs SwiGLU)
    - KV cache support for efficient inference
    
    Args:
        vocab_size: Vocabulary size
        d_model: Model dimension
        n_layers: Number of transformer blocks
        n_heads: Number of attention heads
        d_ff: Feed-forward dimension
        max_seq_len: Maximum sequence length
        norm_type: 'rms' or 'layer'
        mlp_type: 'gelu' or 'swiglu'
        norm_pos: 'pre' or 'post'
        dropout: Dropout probability
    """
    def __init__(
        self, 
        vocab_size: int, 
        d_model: int = 256, 
        n_layers: int = 6, 
        n_heads: int = 4, 
        d_ff: int = 1024,
        max_seq_len: int = 512, 
        norm_type: str = 'rms', 
        mlp_type: str = 'gelu', 
        norm_pos: str = 'pre',
        dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token and position embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dropout_emb = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, norm_type, mlp_type, norm_pos, dropout)
            for _ in range(n_layers)
        ])

        # Output norm and head
        if norm_type == 'rms':
            self.ln_f = RMSNorm(d_model)
        else:
            self.ln_f = LayerNorm(d_model)

        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, 
        idx: torch.Tensor, 
        targets: Optional[torch.Tensor] = None, 
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Optional[Tuple[torch.Tensor, torch.Tensor]]]]:
        B, T = idx.shape
        device = idx.device

        # Create causal mask
        mask = torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)

        # Embeddings
        tok_emb = self.token_emb(idx)
        # Position embeddings - clamp to valid range to avoid index errors
        pos = torch.arange(0, T, device=device).unsqueeze(0)
        # Clamp positions to valid range (0 to max_seq_len-1)
        pos = torch.clamp(pos, 0, self.max_seq_len - 1)
        pos_emb = self.pos_emb(pos)
        x = self.dropout_emb(tok_emb + pos_emb)

        # Process through blocks
        new_cache = []
        for i, block in enumerate(self.blocks):
            block_cache = kv_cache[i] if kv_cache is not None else None
            x, block_new_cache = block(x, mask, block_cache)
            new_cache.append(block_new_cache)

        # Final norm and head
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, new_cache

    def generate(
        self, 
        idx: torch.Tensor, 
        max_new_tokens: int, 
        temperature: float = 1.0, 
        top_k: Optional[int] = None, 
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None
    ) -> torch.Tensor:
        """
        Autoregressive text generation with optional KV cache for efficiency.
        
        Args:
            idx: Input token indices of shape (batch_size, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top-k most likely tokens
            kv_cache: Optional KV cache from previous generation step
        
        Returns:
            Generated token indices of shape (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        with torch.no_grad():
            # Initialize cache if not provided
            if kv_cache is None:
                kv_cache = [None] * len(self.blocks)
            
            # First forward pass: process the full prompt
            if kv_cache[0] is None:
                # Crop to max_seq_len if needed
                if idx.shape[1] > self.max_seq_len:
                    idx = idx[:, -self.max_seq_len:]
                logits, _, kv_cache = self.forward(idx, kv_cache=None)
                # Get logits for last token
                logits = logits[:, -1, :] / temperature
            else:
                # Subsequent passes: only process the new token
                idx_cond = idx[:, -1:]
                logits, _, kv_cache = self.forward(idx_cond, kv_cache=kv_cache)
                logits = logits[:, -1, :] / temperature
            
            # Sample first token
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
            
            # Generate remaining tokens
            for _ in range(max_new_tokens - 1):
                # Process only the new token
                idx_cond = idx[:, -1:]
                logits, _, kv_cache = self.forward(idx_cond, kv_cache=kv_cache)
                logits = logits[:, -1, :] / temperature

                if top_k is not None:
                    v, _ = torch.topk(logits, top_k)
                    logits[logits < v[:, [-1]]] = float('-inf')

                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, idx_next], dim=1)

        return idx

