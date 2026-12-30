import dataclasses

import einops
import torch
import torch.nn as nn

from atlasfold.model.network.diffusion_transformer import AtomTransformerStack
from atlasfold.model.network.misc import LocalAttentionIndex
from atlasfold.model.network.primitives import LayerNorm, LinearNoBias


@dataclasses.dataclass
class AtomAttentionCache:
    """Time-independent atom attention tensors reused across diffusion steps."""

    local_attn_index: LocalAttentionIndex
    enc_pair_bias: torch.Tensor  # [Nblocks, B, 1, W, H, Lq*14, Lk*14]
    dec_pair_bias: torch.Tensor  # [Nblocks, B, 1, W, H, Lq*14, Lk*14]
    atom_c: torch.Tensor  # [B, 1, L, 14, C_a]
    atom_c_qk: tuple[torch.Tensor, torch.Tensor]  # [B, 1, W, Nq/Nk, C_a]
    atom_mask_f: torch.Tensor  # [B, 1, L, 14, 1]
    num_atoms: torch.Tensor  # [B, 1, L, 1]


class AtomAttentionStack(nn.Module):
    def __init__(
        self,
        channel_atom: int = 96,
        channel_atompair: int = 14,
        num_heads: int = 2,
        num_blocks: int = 2,
    ) -> None:
        """Initialize the Atom Attention Encoder layer.

        Parameters
        ----------
        channel_atom : int
            The atom/token dimension.
        channel_atompair : int
            The atom pair dimension (relative positional encoding dimension).
        num_heads : int
            The number of attention heads.
        num_blocks : int
            The number of local attention blocks.
        max_r : int
            The maximum residue distance for local attention.
        """
        super().__init__()
        self.channel_atom: int = channel_atom
        self.num_heads: int = num_heads
        self.num_blocks: int = num_blocks
        self.linear_pair_bais = LinearNoBias(channel_atompair, (num_blocks * num_heads))
        self.stack = AtomTransformerStack(
            channel_atom, channel_atom, num_heads, num_blocks
        )

    def prepare_pair_bias(
        self,
        rel_pos: torch.Tensor,
        atom_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Project atom relative position encodings into mask-folded pair bias."""
        p = self.linear_pair_bais(rel_pos)
        p = einops.rearrange(
            p,
            "... q a1 k a2 (n h) -> n ... h (q a1) (k a2)",
            a1=14,
            a2=14,
            n=self.num_blocks,
            h=self.num_heads,
        ).contiguous()  # (Nblocks, B, 1, W, H, Lq*14, Lk*14)
        inf = self.stack.blocks[0].attention.attn.inf
        # Out-of-place add preserves autograd when called during training.
        return p + (~atom_attn_mask).to(p.dtype).unsqueeze(0).unsqueeze(-3) * (-inf)

    def forward(
        self,
        q: torch.Tensor,
        local_attn_index: LocalAttentionIndex,
        pair_bias: torch.Tensor,
        single_cond_qk: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        q: torch.Tensor
            The atom representations of shape (B, N, L, 14, C_a).
        local_attn_index: LocalAttentionIndex
            Precomputed local attention index.
        pair_bias: torch.Tensor
            Mask-folded pair bias of shape (Nblocks, B, 1, W, H, Lq*14, Lk*14).
        single_cond_qk: tuple[torch.Tensor, torch.Tensor]
            Pre-windowed conditioning tensors for query and key windows.

        Returns
        -------
        q : torch.Tensor
            The updated atom representations of shape (B, N, L, 14, C_a).
        """
        return self.stack(
            q,  # [B, N, L, 14, C_a]
            local_attn_index=local_attn_index,
            single_cond_qk=single_cond_qk,
            pair_bias=pair_bias,  # [Nblocks, B, 1, W, H, Lq*14, Lk*14]
        )


class AtomEncoder(nn.Module):
    def __init__(
        self,
        channel_atom: int = 96,
        channel_atompair: int = 14,
        num_heads: int = 2,
        num_blocks: int = 2,
    ) -> None:
        """Initialize the Atom embedding layer.

        Parameters
        ----------
        channel_atom : int
            The atom/token dimension.
        channel_atompair : int
            The atom pair dimension (relative positional encoding dimension).
        channel_cond : int
            The conditioning dimension.
        """
        super().__init__()
        self.num_heads: int = num_heads
        self.num_blocks: int = num_blocks

        self.embedding_atoms = LinearNoBias(21, 14 * channel_atom)
        self.linear_in = LinearNoBias(3, channel_atom, init="default", precision=32)
        self.stack = AtomAttentionStack(
            channel_atom, channel_atompair, num_heads, num_blocks
        )

    def embed_conditioning(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked atom single conditioning and float atom mask."""
        aatype = batch["aatype"]  # (B, L, 21)
        c = self.embedding_atoms(aatype).unflatten(-1, (14, -1))  # (B, L, 14, C_a)
        c = c.unsqueeze(-4)  # (B, 1, L, 14, C_a)
        mask = batch["atom14_mask"].unsqueeze(1).to(c.dtype)  # (B, 1, L, 14)
        mask = mask[..., None]  # (B, 1, L, 14, 1)
        c = c * mask  # (B, 1, L, 14, C_a)
        return c, mask

    def forward(
        self,
        r_noisy: torch.Tensor,
        cache: AtomAttentionCache,
    ) -> torch.Tensor:
        """Perform the forward pass.
        See Section 3.7 Algorithm 5 AtomAttentionEncoder in AlphaFold3 SI

        Parameters
        ----------
        r_noisy: torch.Tensor
            The noisy atom coordinates of shape (B, N, L, 14, 3).
        cache: AtomAttentionCache
            Precomputed time-independent atom attention tensors.

        Returns
        -------
        q : torch.Tensor
            The atom representations of shape (B, N, L, 14, C_a).
        """
        # (B, N, L, 14, C_a)
        q = (cache.atom_c + self.linear_in(r_noisy)) * cache.atom_mask_f
        q = self.stack(
            q, cache.local_attn_index, cache.enc_pair_bias, cache.atom_c_qk
        )  # (B, N, L, 14, C_a)
        return q * cache.atom_mask_f


class AtomDecoder(nn.Module):
    def __init__(
        self,
        channel_atom: int = 96,
        channel_atompair: int = 14,
        num_heads: int = 2,
        num_blocks: int = 2,
    ) -> None:
        """Initialize the Atom decoding layer."""
        super().__init__()
        self.stack = AtomAttentionStack(
            channel_atom, channel_atompair, num_heads, num_blocks
        )
        self.linear_out = nn.Sequential(
            LayerNorm(channel_atom),
            LinearNoBias(channel_atom, 3, init="final", precision=32),
        )

    def forward(
        self,
        q: torch.Tensor,
        cache: AtomAttentionCache,
    ) -> torch.Tensor:
        """Maps updated representations back to raw 3D coordinate updates.
        See Section 3.7 Algorithm 6 AtomAttentionDecoder in AlphaFold3 SI
        """
        q = self.stack(
            q, cache.local_attn_index, cache.dec_pair_bias, cache.atom_c_qk
        )  # (B, N, L, 14, C_a)
        r_update = self.linear_out(q)  # (B, N, L, 14, 3)
        return r_update * cache.atom_mask_f
