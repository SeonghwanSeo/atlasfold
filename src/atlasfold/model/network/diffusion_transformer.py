import math

import einops
import numpy as np
import torch
import torch.nn as nn

from atlasfold.model.network.attention import CrossAttention, SelfAttention
from atlasfold.model.network.misc import LocalAttentionIndex
from atlasfold.model.network.primitives import (
    AdaLN,
    LayerNorm,
    Linear,
    LinearNoBias,
    SwiGLU,
    Transition,
)
from atlasfold.utils.checkpointing import checkpoint_blocks


class FourierEmbedding(nn.Module):
    """Fourier embedding layer.
    Section 3.7 Algorithm 22 Fourier Embedding
    """

    def __init__(self, channel: int):
        super().__init__()
        self.channel: int = channel
        rng = np.random.default_rng(seed=42)
        w = rng.normal(size=(1, channel)).astype(np.float32)
        b = rng.normal(size=(1, channel)).astype(np.float32)
        self.register_buffer("w", torch.as_tensor(w))
        self.register_buffer("b", torch.as_tensor(b))

    def forward(self, t_hat: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 22 of AlphaFold3 paper."""
        return torch.cos((2 * math.pi) * t_hat[..., None] * self.w + self.b)


class ConditionedTransitionBlock(torch.nn.Module):
    """Conditioned Transition Block
    Section 3.7 Algorithm 25 Conditioned Transition Block
    """

    def __init__(self, channel: int, channel_cond: int, expansion_factor: int = 2):
        super().__init__()
        self.adaln = AdaLN(channel, channel_cond)
        model_dim = int(channel * expansion_factor)
        self.swiglu = SwiGLU(channel, model_dim)
        self.linear_g = Linear(channel_cond, channel, init="gating_closed")
        self.linear_out = LinearNoBias(model_dim, channel, init="default")

    def forward(self, a: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 25 Conditioned Transition Block"""
        a = self.adaln(a, cond)
        b = self.swiglu(a)
        a = torch.sigmoid(self.linear_g(cond)) * self.linear_out(b)
        return a


class SingleConditioning(nn.Module):
    """Diffusion conditioning layer for single representations.
    See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.
    """

    def __init__(
        self,
        channel_s: int = 768,
        channel_cond: int = 384,
        dim_fourier: int = 256,
    ):
        super().__init__()
        self.proj_single_cond = nn.Sequential(
            LayerNorm(channel_s + 21, create_offset=False),
            LinearNoBias(channel_s + 21, channel_cond, init="default", precision=32),
        )

        self.fourier_embed = FourierEmbedding(dim_fourier)
        self.layernorm_fourier = LayerNorm(dim_fourier, create_offset=False)
        self.linear_fourier = LinearNoBias(dim_fourier, channel_cond, init="default")
        self.transitions = nn.ModuleList(
            [Transition(channel_cond, expansion_factor=2) for _ in range(2)]
        )

    def project_single(
        self, batch: dict[str, torch.Tensor], s: torch.Tensor
    ) -> torch.Tensor:
        """Project time-independent single features."""
        s = torch.cat([s, batch["aatype"]], dim=-1)
        return self.proj_single_cond(s)  # [B, L, c_cond]

    def embed_noise(self, c_noise: torch.Tensor) -> torch.Tensor:
        """Embed diffusion noise levels into conditioning space."""
        fourier_embed = self.fourier_embed(c_noise)  # [B, N, d_fourier]
        fourier_embed = self.layernorm_fourier(fourier_embed)
        return self.linear_fourier(fourier_embed)  # [B, N, c_cond]

    def apply_transitions(
        self, s_proj: torch.Tensor, fourier_embed: torch.Tensor
    ) -> torch.Tensor:
        """Combine projected single features with noise embeddings and transitions."""
        s = s_proj[:, None, :, :] + fourier_embed[:, :, None, :]  # [B, N, L, c_cond]
        for transition in self.transitions:
            s = s + transition(s)
        return s

    def forward(
        self, batch: dict[str, torch.Tensor], s: torch.Tensor, c_noise: torch.Tensor
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            The input batch.
        s : torch.Tensor
            Tensor of shape (B, L, c_s) containing single representations.
        c_noise : torch.Tensor
            Tensor of shape (B, N) containing diffusion noise level (or sigma).
            c_noise = 1/4 log(t_hat / sigma_data) (See Algorithm.)

        Returns
        -------
        cond : torch.Tensor
            Tensor of shape (B, N, L, c_s) containing conditioned single embeddings.
        """
        return self.apply_transitions(
            self.project_single(batch, s), self.embed_noise(c_noise)
        )


class PairConditioning(nn.Module):
    """Diffusion conditioning layer for pair representations.
    See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.
    """

    def __init__(
        self,
        channel_z: int = 128,
        channel_bias: tuple[int, int] = (12, 16),
        channel_rel_pos: int = 73,
        inf: float = 1e9,
    ):
        super().__init__()
        self.channel_z: int = channel_z
        self.channel_bias: tuple[int, int] = channel_bias
        self.inf: float = inf

        in_channel = channel_z + channel_rel_pos
        self.layernorm = LayerNorm(in_channel, create_offset=False)
        self.linear = LinearNoBias(in_channel, channel_z, init="default", precision=32)
        self.transitions = nn.ModuleList(
            [Transition(channel_z, expansion_factor=2) for _ in range(2)]
        )

        # To bias
        nblock, nhead = channel_bias
        self.layernorm_bias = LayerNorm(channel_z, create_offset=False)
        self.linear_bias = LinearNoBias(channel_z, nblock * nhead)

    def forward(self, batch: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            The input batch.
        z : torch.Tensor
            Tensor of shape (B, L, L, c_z) containing pair representations.

        Returns
        -------
        pair_bias : torch.Tensor
            Tensor of shape (n_block, B, n_head, L, L) containing attention bias
            with sequence mask folded in.
        """
        # Concatenate relative positional encoding
        rel_pos = batch["seq_rel_pos"]  # [B, L, L, c_rel_pos]
        z = torch.cat((z, rel_pos), dim=-1)
        z = self.linear(self.layernorm(z))  # [B, L, L, c_z]

        # Apply transitions
        for transition in self.transitions:
            z = z + transition(z)

        # Convert to attention bias
        pair_bias = self.linear_bias(self.layernorm_bias(z))
        # Reshape to (n_block, B, n_head, L, L) and fold sequence mask
        pair_bias = einops.rearrange(
            pair_bias,
            "... q k (n h) -> n ... h q k",
            n=self.channel_bias[0],
            h=self.channel_bias[1],
        ).contiguous()
        seq_mask = batch["seq_mask"]  # [B, L]
        pair_bias = (
            pair_bias
            + ((~seq_mask).to(pair_bias.dtype) * (-self.inf))[None, :, None, None, :]
        )
        return pair_bias


class DiffusionTransformerStack(nn.Module):
    """Global Attention Diffusion Transformer Stack."""

    def __init__(
        self,
        channel_a: int,
        channel_cond: int | None,
        num_heads: int,
        num_blocks: int,
        use_pair_bias: bool = True,
        blocks_per_ckpt: int | None = None,
    ):
        """Initialize the diffusion transformer.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_cond : int | None
            The single conditioning dimension.
        num_heads : int
            The number of heads.
        num_blocks : int
            The number of blocks.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint
        """
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                DiffusionTransformerBlock(
                    channel_a, channel_cond, num_heads, use_pair_bias
                )
                for _ in range(num_blocks)
            ]
        )
        self.blocks_per_ckpt: int | None = blocks_per_ckpt

    def forward(
        self,
        a: torch.Tensor,
        mask: torch.Tensor | None,
        single_cond: torch.Tensor | None,
        pair_bias: torch.Tensor | None,
    ):
        """Global attention diffusion transformer

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        mask : torch.Tensor | None
            The attention mask tensor (*, L), or None if folded into pair_bias.
        single_cond : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        pair_bias : torch.Tensor | None
            The pair bias tensor (num_blocks, *, num_heads, L, L)
        """
        if self.blocks_per_ckpt is None or not self.training:
            for i, block in enumerate(self.blocks):
                pair_bias_i = pair_bias[i] if pair_bias is not None else None
                a = block(a, mask, single_cond=single_cond, pair_bias=pair_bias_i)
        else:
            if pair_bias is not None:
                # Move block dimension to batch dimension for checkpointing
                a = checkpoint_blocks(
                    self.blocks,
                    args=(a,),
                    static_args={"single_cond": single_cond, "mask": mask},
                    layer_args={"pair_bias": pair_bias},
                    blocks_per_ckpt=self.blocks_per_ckpt,
                )[0]
            else:
                a = checkpoint_blocks(
                    self.blocks,
                    args=(a,),
                    static_args={
                        "single_cond": single_cond,
                        "mask": mask,
                        "pair_bias": None,
                    },
                    blocks_per_ckpt=self.blocks_per_ckpt,
                )[0]
        return a


class DiffusionTransformerBlock(nn.Module):
    """Global Attention Diffusion Transformer Block."""

    def __init__(
        self,
        channel_a: int,
        channel_cond: int | None,
        num_heads: int,
        use_pair_bias: bool = True,
    ):
        """Initialize the diffusion transformer block.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_cond : int
            The single conditioning dimension.
        num_heads : int
            The number of heads.
        use_pair_bias : bool, optional
            Whether to use pair bias in attention, by default True
        """
        super().__init__()
        self.use_conditioning: bool = channel_cond is not None
        self.attention = SelfAttention(
            channel_a, num_heads, channel_cond, use_pair_bias=use_pair_bias
        )
        if self.use_conditioning:
            assert channel_cond is not None
            self.transition = ConditionedTransitionBlock(channel_a, channel_cond)
        else:
            self.transition = Transition(channel_a, expansion_factor=2)

    def forward(
        self,
        a: torch.Tensor,
        mask: torch.Tensor | None,
        single_cond: torch.Tensor | None,
        pair_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Global attention diffusion transformer block

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        single_cond : torch.Tensor | None
            The single conditioning tensor (*, L, c_cond)
        mask : torch.Tensor | None
            The attention mask tensor (*, L), or None if folded into pair_bias.
        pair_bias : torch.Tensor | None
            The pair bias tensor (*, H, L, L)

        Returns
        -------
        a : torch.Tensor
            The output single representation tensor (*, L, c_a)
        """
        a = a + self.attention(a, mask, pair_bias, single_cond)
        if self.use_conditioning:
            a = a + self.transition(a, single_cond)
        else:
            a = a + self.transition(a)
        return a


# ============================================================
# Local attention transformer (atom-level)
# ============================================================
class AtomTransformerStack(nn.Module):
    """Diffusion Transformer Stack with Local Attention."""

    def __init__(
        self,
        channel_a: int,
        channel_cond: int | None,
        num_heads: int,
        num_blocks: int,
        use_pair_bias: bool = True,
    ):
        """Initialize the diffusion transformer.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_cond : int
            The single conditioning dimension.
        num_heads : int
            The number of heads.
        num_blocks : int
            The number of blocks.
        use_pair_bias : bool, optional
            Whether to use pair bias in attention, by default True
        """
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AtomTransformerBlock(channel_a, channel_cond, num_heads, use_pair_bias)
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        a: torch.Tensor,
        local_attn_index: LocalAttentionIndex,
        single_cond_qk: tuple[torch.Tensor, torch.Tensor],
        pair_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, 14, c_a)
        local_attn_index : LocalAttentionIndex
            The local attention index
        single_cond_qk : tuple[torch.Tensor, torch.Tensor]
            Pre-windowed query and key conditioning tensors.
        pair_bias : torch.Tensor | None
            The mask-folded pair bias tensor
            (num_blocks, *, num_heads, Lq * 14, Lk * 14).

        Returns
        -------
        a : torch.Tensor
            The output single representation tensor (*, L, 14, c_a)
        """
        W, Lq, Lk = local_attn_index.W, local_attn_index.Lq, local_attn_index.Lk
        single_cond_q, single_cond_k = single_cond_qk

        lead_shape = a.shape[:-3]
        channel_a = a.shape[-1]
        for i, block in enumerate(self.blocks):
            # [*, L, 14, c_a] -> [*, W, Nq/Nk, c_a]
            a_q = a.reshape(*lead_shape, W, Lq * 14, channel_a)
            a_k = local_attn_index.to_k(a, dim=-3).reshape(
                *lead_shape, W, Lk * 14, channel_a
            )
            # Apply attention block
            pair_bias_i = pair_bias[i] if pair_bias is not None else None
            a_q = block(a_q, a_k, None, single_cond_q, single_cond_k, pair_bias_i)
            # [*, W, Nq, c_a] -> [*, L, 14, c_a]
            a = a_q.reshape(*lead_shape, W * Lq, 14, channel_a)
        return a


class AtomTransformerBlock(nn.Module):
    def __init__(
        self,
        channel_a: int,
        channel_cond: int | None,
        num_heads: int,
        use_pair_bias: bool = True,
    ):
        """Initialize the diffusion transformer block.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_cond : int
            The single conditioning dimension.
        num_heads : int
            The number of heads.
        use_pair_bias : bool, optional
            Whether to use pair bias in attention, by default True
        """
        super().__init__()
        self.use_conditioning = channel_cond is not None
        self.attention = CrossAttention(
            channel_a, num_heads, channel_cond, use_pair_bias=use_pair_bias
        )
        if self.use_conditioning:
            assert channel_cond is not None
            self.transition = ConditionedTransitionBlock(channel_a, channel_cond)
        else:
            self.transition = Transition(channel_a, expansion_factor=2)

    def forward(
        self,
        a_q: torch.Tensor,
        a_k: torch.Tensor,
        mask: torch.Tensor | None,
        single_cond_q: torch.Tensor | None,
        single_cond_k: torch.Tensor | None,
        pair_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a_q : torch.Tensor
            The query single representation tensor (*, Lq, c_a)
        a_k : torch.Tensor
            The key single representation tensor (*, Lk, c_a)
        mask : torch.Tensor | None
            The attention mask tensor (*, Lk), or None if folded into pair_bias.
        pair_bias : torch.Tensor | None
            The pair bias tensor (*, n_head, Lq, Lk)
        cond_q : torch.Tensor
            The single conditioning tensor (*, Lq, c_s)
        cond_k : torch.Tensor
            The key single conditioning tensor (*, Lk, c_s)

        Returns
        -------
        a_q : torch.Tensor
            The output single representation tensor (*, Lq, c_a)
        """
        a_q = a_q + self.attention(
            a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k
        )
        if self.use_conditioning:
            a_q = a_q + self.transition(a_q, single_cond_q)
        else:
            a_q = a_q + self.transition(a_q)
        return a_q
