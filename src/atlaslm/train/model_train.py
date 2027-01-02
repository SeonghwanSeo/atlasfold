import math

import torch
from torch import nn

from atlaslm.alphabet import Alphabet
from atlaslm.layers import RegressionHead
from atlaslm.layers.attention import MultiHeadAttention
from atlaslm.layers.rotary import RotaryEmbedding
from atlaslm.layers.transformer_stack import SwiGLU, TransformerBlock

try:
    from torch.nn.attention.varlen import varlen_attn  # type: ignore
except ImportError:
    varlen_attn = None  # type: ignore


class MultiHeadAttentionVarLen(MultiHeadAttention):
    """Multi-head attention using packed PyTorch varlen_attn."""

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Compute packed multi-head self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Packed input tensor of shape (total_tokens, d_model).
        pos_id : torch.Tensor
            Per-token rotary position indices of shape (total_tokens,).
        cu_seqlens : torch.Tensor
            Cumulative sequence lengths of shape (num_sequences + 1,).
        max_seqlen : int
            Maximum individual sequence length in the packed batch.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (total_tokens, d_model).
        """
        total_tokens, d_model = x.shape
        n_heads, d_head = self.n_heads, self.d_head

        q, k, v = self.layernorm_qkv(x).chunk(3, dim=-1)
        q, k = self.q_ln(q).to(q.dtype), self.k_ln(k).to(k.dtype)

        q, k, v = (t.view(total_tokens, n_heads, d_head) for t in (q, k, v))
        q, k = self.rotary(q, k, pos_id)

        context_lhd = varlen_attn(  # type: ignore
            q,
            k,
            v,
            cu_seq_q=cu_seqlens,
            cu_seq_k=cu_seqlens,
            max_q=max_seqlen,
            max_k=max_seqlen,
        )
        return self.out_proj(context_lhd.view(total_tokens, d_model))


class TransformerBlockVarLen(nn.Module):
    """Transformer block using packed varlen_attn."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        bias: bool = False,
        expansion_ratio: float = 4.0,
        residue_scaling_factor: float = 1.0,
        qk_layernorm: bool = True,
        rotary: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = int(((expansion_ratio * d_model) + 255) // 256 * 256)
        self.attn = MultiHeadAttentionVarLen(d_model, n_heads, bias, qk_layernorm, rotary)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim * 2, bias=bias),
            SwiGLU(),
            nn.Linear(hidden_dim, d_model, bias=bias),
        )
        self.scaling_factor: float = 1 / residue_scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        r1 = self.attn(x, pos_id, cu_seqlens, max_seqlen)
        x = torch.add(x, r1, alpha=self.scaling_factor)
        r2 = self.ffn(x)
        x = torch.add(x, r2, alpha=self.scaling_factor)
        return x


class TransformerStackForTrain(nn.Module):
    """Training transformer stack matching AtlasLM state dict keys."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        attn_type: str = "varlen_attn",
        scale_residue: bool = True,
        bias: bool = False,
        qk_layernorm: bool = True,
        expansion_ratio: float = 8 / 3,
    ) -> None:
        super().__init__()
        if attn_type not in ("sdpa", "varlen_attn"):
            raise ValueError(
                f"Unsupported attn_type: {attn_type}. Expected 'sdpa' or 'varlen_attn'."
            )
        if attn_type == "varlen_attn" and varlen_attn is None:
            raise RuntimeError(
                "attn_type='varlen_attn' requires torch.nn.attention.varlen.varlen_attn "
                "(PyTorch >= 2.10)."
            )

        self.d_model: int = d_model
        self.n_heads: int = n_heads
        self.n_layers: int = n_layers
        self.attn_type: str = attn_type

        residue_scaling_factor = math.sqrt(n_layers / 36) if scale_residue else 1.0
        rotary = RotaryEmbedding(d_model // n_heads)
        block_cls = (
            TransformerBlockVarLen if attn_type == "varlen_attn" else TransformerBlock
        )
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    d_model,
                    n_heads,
                    residue_scaling_factor=residue_scaling_factor,
                    expansion_ratio=expansion_ratio,
                    bias=bias,
                    qk_layernorm=qk_layernorm,
                    rotary=rotary,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        seq_id: torch.Tensor | None = None,
        pos_id: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        if self.attn_type == "sdpa":
            for block in self.blocks:
                x, _ = block(x, seq_id)
        else:
            if pos_id is None or cu_seqlens is None or max_seqlen is None:
                raise ValueError(
                    "pos_id, cu_seqlens, and max_seqlen are required for varlen_attn."
                )
            for block in self.blocks:
                x = block(x, pos_id, cu_seqlens, max_seqlen)
        return self.norm(x)


class AtlasLMForTrain(nn.Module):
    """AtlasLM model for masked language modeling training.

    Matches the state dict layout of atlaslm.AtlasLM without allocating
    intermediate hidden-state or attention-map lists during training.

    Parameters
    ----------
    d_model : int, optional
        Model hidden dimension.
    n_heads : int, optional
        Number of self-attention heads.
    n_layers : int, optional
        Number of transformer blocks.
    attn_type : str, optional
        Attention backend: sdpa or varlen_attn.
    """

    def __init__(
        self,
        d_model: int = 2304,
        n_heads: int = 36,
        n_layers: int = 48,
        attn_type: str = "varlen_attn",
    ) -> None:
        super().__init__()
        self.d_model: int = d_model
        self.n_heads: int = n_heads
        self.n_layers: int = n_layers
        self.attn_type: str = attn_type

        self.alphabet: Alphabet = Alphabet()
        self.vocab_size: int = len(self.alphabet)

        self.embed = nn.Embedding(64, d_model)
        self.transformer = TransformerStackForTrain(
            d_model, n_heads, n_layers, attn_type=attn_type
        )
        self.sequence_head = RegressionHead(d_model, 64)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute masked language modeling logits for a training batch.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            Collated batch dictionary matching the configured attn_type.

        Returns
        -------
        torch.Tensor
            Token logits with trailing vocabulary dimension 64.
        """
        if self.attn_type == "sdpa":
            input_ids = batch["input_ids"]
            seq_id = batch["seq_id"]
            x = self.embed(input_ids)
            x = self.transformer(x, seq_id=seq_id)
            return self.sequence_head(x)

        input_ids = batch["input_ids"]
        pos_id = batch["pos_id"]
        cu_seqlens = batch["cu_seqlens"]
        max_seqlen = batch["max_seqlen"]
        x = self.embed(input_ids)
        x = self.transformer(
            x, pos_id=pos_id, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
        )
        return self.sequence_head(x)
