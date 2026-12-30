import dataclasses
import math
from collections.abc import Callable
from typing import TypeVar

import einops
import numpy as np
import torch
import torch.nn as nn

from atlasfold.model.network.atom_attention import (
    AtomAttentionCache,
    AtomDecoder,
    AtomEncoder,
)
from atlasfold.model.network.diffusion_transformer import (
    DiffusionTransformerStack,
    PairConditioning,
    SingleConditioning,
)
from atlasfold.model.network.misc import LocalAttentionIndex
from atlasfold.model.network.primitives import LayerNorm, LinearNoBias
from atlasfold.utils.geometry.random_augment import random_rotations_torch

SIGMA_DATA = 16.0

_ScalarOrTensor = TypeVar("_ScalarOrTensor", float, torch.Tensor)


@dataclasses.dataclass(kw_only=True)
class SamplingConfig:
    num_steps: int = 200
    sigma_min: float = 0.0004
    sigma_max: float = 160.0
    rho: float = 7
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5

    # Optional configurations
    chunk_size: int | None = 5  # If None, no chunking is applied.

    def get_sigmas(self) -> list[float]:
        """Get the noise schedule."""
        steps = np.linspace(0, 1, self.num_steps + 1)
        inv_rho = 1 / self.rho
        sigma_max_pow = self.sigma_max**inv_rho
        sigma_min_pow = self.sigma_min**inv_rho
        sigmas = sigma_max_pow + steps * (sigma_min_pow - sigma_max_pow)
        sigmas = (sigmas**self.rho) * SIGMA_DATA
        return sigmas.tolist()


class DiffusionModule(nn.Module):
    def __init__(
        self,
        channel_a: int = 768,
        channel_atom: int = 96,
        channel_atompair: int = 14,
        channel_cond: int = 384,
        num_heads: int = 16,
        num_blocks: int = 12,
        num_atom_heads: int = 2,
        num_atom_blocks: int = 2,
        blocks_per_ckpt: int | None = None,
    ) -> None:
        """Initialize the diffusion module.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_atom : int
            The atom representation dimension.
        channel_atompair : int
            The atom relative position encoding dimension.
        channel_s : int
            The single conditioning dimension.
        num_heads : int
            The number of attention heads.
        num_blocks : int
            The number of transformer blocks.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint for gradient checkpointing,
            by default None.
        """
        super().__init__()
        self.channel_a: int = channel_a
        self.num_blocks: int = num_blocks
        self.channel_cond: int = channel_cond
        self.num_heads: int = num_heads

        # Atom attention encoder
        self.atom_encoder = AtomEncoder(
            channel_atom, channel_atompair, num_atom_heads, num_atom_blocks
        )

        # Global transformer stack
        self.proj_q_to_a = nn.Sequential(
            LinearNoBias(channel_atom, channel_a, init="default"),
            nn.ReLU(),
        )

        self.proj_s_to_a = nn.Sequential(
            LayerNorm(channel_cond, create_offset=False),
            LinearNoBias(channel_cond, channel_a, init="final", precision=32),
        )

        self.diffusion_transformer = DiffusionTransformerStack(
            channel_a=channel_a,
            channel_cond=channel_cond,
            num_blocks=num_blocks,
            num_heads=num_heads,
            blocks_per_ckpt=blocks_per_ckpt,
        )

        # Atom attention decoder
        self.proj_a_to_q = nn.Sequential(
            LayerNorm(channel_a, create_offset=False),
            LinearNoBias(channel_a, 14 * channel_atom, init="default"),
        )

        self.atom_decoder = AtomDecoder(
            channel_atom, channel_atompair, num_atom_heads, num_atom_blocks
        )

    def build_atom_cache(self, batch: dict[str, torch.Tensor]) -> AtomAttentionCache:
        """Precompute time-independent atom attention tensors for a batch."""
        mask = batch["atom14_mask"].unsqueeze(1)  # (B, 1, L, 14)
        with torch.autocast(mask.device.type, enabled=False):
            # HACK: Our code is hard-coded to window_size=4 and max_r=4.
            local_attn_index = LocalAttentionIndex(
                batch["res_idx"].unsqueeze(1),  # (B, 1, L)
                batch["asym_id"].unsqueeze(1),  # (B, 1, L)
                batch["seq_mask"].unsqueeze(1),  # (B, 1, L)
                window_size=4,
                max_r=4,
            )
            W, Lq, Lk = local_attn_index.W, local_attn_index.Lq, local_attn_index.Lk

            atom_attn_mask = einops.repeat(
                local_attn_index.attn_mask, "... q k -> ... (q 14) (k 14)"
            )  # [B, 1, W, Lq*14, Lk*14]
            mask_k = local_attn_index.to_k(mask, dim=-2)  # [B, 1, W, Lk, 14]
            atom_attn_mask = atom_attn_mask & einops.rearrange(
                mask_k, "... w k a -> ... w 1 (k a)", a=14
            )

            # [B, 1, W, Lq, 14, Lk, 14, bins]
            rel_pos = batch["atom_rel_pos"].unsqueeze(1)
            assert rel_pos.shape[2:7] == (W, Lq, 14, Lk, 14), (
                f"Expected rel_pos shape (B, 1, {W}, {Lq}, 14, {Lk}, 14), "
                f"but got {rel_pos.shape}."
            )
            enc_pair_bias = self.atom_encoder.stack.prepare_pair_bias(
                rel_pos, atom_attn_mask
            )  # [Nblocks, B, 1, W, H, Lq*14, Lk*14]
            dec_pair_bias = self.atom_decoder.stack.prepare_pair_bias(
                rel_pos, atom_attn_mask
            )  # [Nblocks, B, 1, W, H, Lq*14, Lk*14]

            atom_c, atom_mask_f = self.atom_encoder.embed_conditioning(batch)
            atom_c_q = atom_c.reshape(
                *atom_c.shape[:-3], W, Lq * 14, atom_c.shape[-1]
            )  # [B, 1, W, Lq*14, C_a]
            atom_c_k = local_attn_index.to_k(atom_c, dim=-3).reshape(
                *atom_c.shape[:-3], W, Lk * 14, atom_c.shape[-1]
            )  # [B, 1, W, Lk*14, C_a]
            num_atoms = (
                batch["atom14_mask"].float().sum(-1)[:, None, :, None].clamp(1.0)
            )  # [B, 1, L, 1]

        return AtomAttentionCache(
            local_attn_index=local_attn_index,
            enc_pair_bias=enc_pair_bias,
            dec_pair_bias=dec_pair_bias,
            atom_c=atom_c,
            atom_c_qk=(atom_c_q, atom_c_k),
            atom_mask_f=atom_mask_f,
            num_atoms=num_atoms,
        )

    # === Main forward function for training === #
    def forward(
        self,
        batch: dict[str, torch.Tensor],
        r_noisy: torch.Tensor,
        single_cond: torch.Tensor,
        pair_bias: torch.Tensor,
        *,
        cache: AtomAttentionCache | None = None,
    ) -> torch.Tensor:
        """Single diffusion step forward pass

        See Section 3.7 Algorithm 20 Diffusion Module in AlphaFold3 SI

        Parameters
        ----------
        batch: dict[str, torch.Tensor]
            The input batch.
        r_noisy: torch.Tensor
            The noisy atom positions, shape [B, N, L, 14, 3],
            where N is number of diffusion samples.
        single_cond: torch.Tensor
            The single conditioning, shape [B, N, L, c_s].
        pair_bias: torch.Tensor
            The mask-folded pair bias for the diffusion transformer,
            shape [Nblock, B, Nhead, L, L].
        cache: AtomAttentionCache | None, optional
            Precomputed time-independent tensors for inference rollouts.

        Returns
        -------
        r_update : torch.Tensor
            The scaled updated atom positions, shape [B, N, L, 14, 3].
        """
        if cache is None:
            cache = self.build_atom_cache(batch)

        # Atom encoder
        with torch.autocast(r_noisy.device.type, enabled=False):
            q = self.atom_encoder(r_noisy, cache)  # [B, N, L, 14, C_a]

        a = self.proj_q_to_a(q).sum(dim=-2) / cache.num_atoms  # [B, N, L, c_a]

        # Global transformer stack
        a = a.float()
        a = a + self.proj_s_to_a(single_cond)  # [B, N, L, c_a]

        a = self.diffusion_transformer(
            a,  # [B, N, L, c_a]
            mask=None,  # seq_mask is folded into pair_bias
            single_cond=single_cond,  # [B, N, L, c_s]
            pair_bias=pair_bias.unsqueeze(2),  # [Nblock, B, 1, Nhead, L, L]
        )  # [B, N, L, c_a]

        # Atom decoder
        q = q + self.proj_a_to_q(a).unflatten(-1, (14, -1))  # [B, N, L, 14, C_a]

        with torch.autocast(r_noisy.device.type, enabled=False):
            r_update = self.atom_decoder(q, cache)  # [B, N, L, 14, 3]

        return r_update


class DiffusionHead(nn.Module):
    def __init__(
        self,
        channel_a: int = 768,
        channel_atom: int = 96,
        channel_cond: int = 384,
        channel_s: int = 768,
        channel_z: int = 192,
        num_heads: int = 16,
        num_blocks: int = 12,
        num_atom_heads: int = 2,
        num_atom_blocks: int = 2,
        seq_rel_pos_bins: int = 73,
        atom_rel_pos_bins: int = 14,
        # For training
        blocks_per_ckpt: int | None = None,
    ) -> None:
        """Initialize the diffusion module.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_atom : int
            The atom representation dimension.
        channel_cond : int
            The conditioning dimension for the diffusion module.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pair conditioning dimension.
        num_heads : int
            The number of attention heads.
        num_blocks : int
            The number of transformer blocks.
        num_atom_enc_heads : int
            The number of attention heads in the atom encoder.
        num_atom_enc_blocks : int
            The number of blocks in the atom encoder.
        num_atom_dec_heads : int
            The number of attention heads in the atom decoder.
        num_atom_dec_blocks : int
            The number of blocks in the atom decoder.
        seq_rel_pos_bins : int
            The number of bins for the sequence relative positional encoding.
        atom_rel_pos_bins : int
            The number of bins for the atom relative positional encoding.

        # For training
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint for gradient checkpointing,
            by default None.
        """
        super().__init__()
        # Diffision pre-conditioning
        self.sigma_data: float = SIGMA_DATA
        self._graph_stream: torch.cuda.Stream | None = None

        # Diffusion conditioning
        self.single_conditioning = SingleConditioning(
            channel_s, channel_cond, dim_fourier=256
        )
        self.pair_conditioning = PairConditioning(
            channel_z, (num_blocks, num_heads), channel_rel_pos=seq_rel_pos_bins
        )
        # Diffusion module
        self.score_model = DiffusionModule(
            channel_a=channel_a,
            channel_atom=channel_atom,
            channel_atompair=atom_rel_pos_bins,
            channel_cond=channel_cond,
            num_heads=num_heads,
            num_blocks=num_blocks,
            num_atom_heads=num_atom_heads,
            num_atom_blocks=num_atom_blocks,
            blocks_per_ckpt=blocks_per_ckpt,
        )

    # ============================================================
    # EDM Pre-conditioning
    # ============================================================
    def c_skip(self, t_hat: _ScalarOrTensor) -> _ScalarOrTensor:
        return (self.sigma_data**2) / (t_hat**2 + self.sigma_data**2)

    def c_out(self, t_hat: _ScalarOrTensor) -> _ScalarOrTensor:
        _sqrt = lambda x: math.sqrt(x) if isinstance(x, float) else torch.sqrt(x)  # noqa
        return t_hat * self.sigma_data / _sqrt(self.sigma_data**2 + t_hat**2)  # type: ignore

    def c_in(self, t_hat: _ScalarOrTensor) -> _ScalarOrTensor:
        _sqrt = lambda x: math.sqrt(x) if isinstance(x, float) else torch.sqrt(x)  # noqa
        return 1 / _sqrt(t_hat**2 + self.sigma_data**2)  # type: ignore

    def c_noise(self, t_hat: _ScalarOrTensor) -> _ScalarOrTensor:
        _log = lambda x: math.log(x) if isinstance(x, float) else torch.log(x)  # noqa
        _clip = lambda x, v: max(x, v) if isinstance(x, float) else x.clamp(v)  # noqa
        return _log(_clip(t_hat / self.sigma_data, 1e-20)) * 0.25  # type: ignore

    # ============================================================
    # For inference
    # ============================================================
    @torch.no_grad()
    def sample(
        self,
        batch: dict[str, torch.Tensor],
        s: torch.Tensor,
        z: torch.Tensor,
        num_samples: int = 1,
        config: SamplingConfig | None = None,
        *,
        use_tf32: bool = False,
    ) -> torch.Tensor:
        """Sample structures via diffusion sampling.
        See Section 3.7: Algorithm 18 of AlphaFold3 paper.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            The input batch.
        s : torch.Tensor
            The single representation, shape [B, L, c_s].
        z : torch.Tensor
            The pair representation, shape [B, L, L, c_z].
        num_samples : int
            The number of samples to generate for each input in the batch.
        config : SamplingConfig
            The sampling configuration.
        use_tf32 : bool, optional
            Whether to enable TF32 float32 matmul precision during diffusion sampling.

        Returns
        -------
        coords : torch.Tensor
            The sampled atom coordinates, shape [B, N, L, 14, 3].
        """
        config = SamplingConfig() if config is None else config
        device = s.device

        # Scope TF32 to diffusion sampling only so the trunk keeps full fp32 precision.
        prev_matmul_precision = (
            torch.get_float32_matmul_precision()
            if use_tf32 and device.type == "cuda"
            else None
        )
        if prev_matmul_precision is not None:
            torch.set_float32_matmul_precision("high")

        try:
            B, L = batch["aatype_int"].shape
            N = num_samples
            mask = batch["atom14_mask"].unsqueeze(1)  # (B, 1, L, 14)

            def sample_noise() -> torch.Tensor:
                """Sample noise with synchronized randomness across different inputs.
                This ensures that the resulting coordinates are the same regardless of
                batch size.
                """
                return torch.randn(
                    size=(1, N, L, 14, 3), device=device, dtype=torch.float32
                ).expand(B, -1, -1, -1, -1)  # (B, N, L, 14, 3)

            # Get noise schedule and precompute per-step noise embeddings
            sigmas: list[float] = config.get_sigmas()
            t_hats = [
                sigmas[step - 1]
                * (1 + config.gamma_0 * (sigmas[step] > config.gamma_min))
                for step in range(1, config.num_steps + 1)
            ]
            c_noises = torch.tensor(
                [self.c_noise(t_hat) for t_hat in t_hats],
                device=device,
                dtype=torch.float32,
            ).unsqueeze(-1)  # [num_steps, 1]
            fourier_embeds = self.single_conditioning.embed_noise(
                c_noises
            )  # [num_steps, 1, c_cond]

            inv_mask_5d = ~mask[..., None]  # (B, 1, L, 14, 1)
            x = sigmas[0] * sample_noise()  # (B, N, L, 14, 3)
            x.masked_fill_(inv_mask_5d, 0.0)  # apply atom mask

            # Compute time-independent variables once outside the denoising loop
            s_proj = self.single_conditioning.project_single(batch, s)  # [B, L, c_cond]
            pair_bias = self.pair_conditioning(batch, z)  # [Nblock, B, H, L, L]
            del z
            cache = self.score_model.build_atom_cache(batch)
            denoise_step = self._make_denoise_step(
                batch,
                s_proj,
                fourier_embeds[0:1],
                pair_bias,
                cache,
                num_samples=N,
                chunk_size=config.chunk_size,
            )

            # Gradually denoise
            for step in range(1, config.num_steps + 1):
                x = self.random_augmentation(x, mask)

                sigma_tm, sigma_t = sigmas[step - 1], sigmas[step]
                t_hat: float = t_hats[step - 1]
                noise_var: float = config.noise_scale**2 * (t_hat**2 - sigma_tm**2)
                eps = math.sqrt(noise_var) * sample_noise()  # (B, N, L, 14, 3)
                eps.masked_fill_(inv_mask_5d, 0.0)  # apply atom mask
                x_noisy = x + eps

                x_denoised = denoise_step(x_noisy, t_hat, fourier_embeds[step - 1 : step])
                delta = (x_noisy - x_denoised) / t_hat
                x = x_noisy + config.step_scale * (sigma_t - t_hat) * delta
        finally:
            if prev_matmul_precision is not None:
                torch.set_float32_matmul_precision(prev_matmul_precision)

        return x

    @staticmethod
    def random_augmentation(coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, L, _, _ = coords.shape
        coords = coords.view(B, N, L * 14, 3)
        inv_mask_flat = ~mask.view(B, -1, L * 14, 1)  # [B, 1, L*14, 1]

        with torch.autocast(coords.device.type, enabled=False):
            # Sync-free centering (avoids mask.any() host sync in do_centering).
            safe_coords = coords.masked_fill(inv_mask_flat, 0.0)
            total_mass = (
                mask.view(B, -1, L * 14).sum(-1, keepdim=True).clamp(1)[..., None]
            )  # [B, 1, 1, 1]
            center = safe_coords.sum(dim=-2, keepdim=True) / total_mass  # [B, N, 1, 3]
            coords = coords - center

            R = random_rotations_torch((N,), coords.device)  # [N, 3, 3]
            coords = coords @ R.unsqueeze(0)  # [B, N, L*14, 3]

            noise = torch.randn((1, N, 1, 3), device=coords.device)  # [1, N, 1, 3]
            coords.add_(noise)

            # Mask out
            coords.masked_fill_(inv_mask_flat, 0.0)
        return coords.view(B, N, L, 14, 3)

    def inference_step(
        self,
        batch: dict[str, torch.Tensor],
        x_noisy: torch.Tensor,
        t_hat: float,
        single_cond: torch.Tensor,
        pair_bias: torch.Tensor,
        chunk_size: int | None = None,
        *,
        cache: AtomAttentionCache | None = None,
    ) -> torch.Tensor:
        """Forward pass through the score model.
        See Section 3.7: Algorithm 5 Diffusion Module in AlphaFold3 SI.

        Parameters
        ----------
        batch : dict[str, torch.Tensor]
            The input batch.
        x_noisy : torch.Tensor
            Noisy atom coordinates. Shape (B, N, L, 14, 3).
        t_hat : float
            Diffusion noise level (or sigmas of EDM).
        single_cond : torch.Tensor
            The single conditioning, shape [B, N, L, c_s].
        pair_bias : torch.Tensor
            The pair bias for the token transformer, shape [Nblock, B, H, L, L].
        chunk_size : int | None, optional
            Number of diffusion samples to process per chunk.
        cache : AtomAttentionCache | None, optional
            Precomputed time-independent tensors for inference rollouts.

        Returns
        -------
        x_out : torch.Tensor
            Denoised atom coordinates. Shape (B, N, L, 14, 3).
        """
        B, N, L, _, _ = x_noisy.shape

        c_in, c_skip, c_out = self.c_in(t_hat), self.c_skip(t_hat), self.c_out(t_hat)

        # Input conditioning
        r_noisy = c_in * x_noisy

        if chunk_size is None or chunk_size >= N:
            r_update = self.score_model(
                batch, r_noisy, single_cond, pair_bias, cache=cache
            )
        else:
            r_update = torch.zeros_like(r_noisy)
            for st in range(0, r_noisy.shape[1], chunk_size):
                end = min(st + chunk_size, r_noisy.shape[1])
                _r_noisy = r_noisy[:, st:end]
                _single_cond = (
                    single_cond if single_cond.shape[1] == 1 else single_cond[:, st:end]
                )
                r_update[:, st:end] = self.score_model(
                    batch, _r_noisy, _single_cond, pair_bias, cache=cache
                )

        # Output conditioning
        mask = (
            cache.atom_mask_f
            if cache is not None
            else batch["atom14_mask"].view(B, 1, L, 14, 1)
        )
        x_out = c_skip * x_noisy + c_out * r_update
        x_out = x_out * mask  # apply atom mask

        return x_out

    def _make_denoise_step(
        self,
        batch: dict[str, torch.Tensor],
        s_proj: torch.Tensor,
        fourier_template: torch.Tensor,
        pair_bias: torch.Tensor,
        cache: AtomAttentionCache,
        num_samples: int,
        chunk_size: int | None,
    ) -> Callable[[torch.Tensor, float, torch.Tensor], torch.Tensor]:
        """Return a per-step denoiser using a CUDA graph when eligible, else eager."""
        device = s_proj.device
        chunk_n = num_samples if chunk_size is None else min(num_samples, chunk_size)
        # Fall back to eager on non-CUDA or when uneven tail chunks prevent
        # replaying a single fixed-shape CUDA graph.
        if device.type != "cuda" or num_samples % chunk_n != 0:

            def denoise_step(
                x_noisy: torch.Tensor, t_hat: float, fourier_step: torch.Tensor
            ) -> torch.Tensor:
                single_cond = self.single_conditioning.apply_transitions(
                    s_proj, fourier_step
                )
                return self.inference_step(
                    batch,
                    x_noisy,
                    t_hat,
                    single_cond,
                    pair_bias,
                    chunk_size=chunk_size,
                    cache=cache,
                )

            return denoise_step

        B, L = batch["aatype_int"].shape
        buf_r_noisy = torch.zeros(
            (B, chunk_n, L, 14, 3), device=device, dtype=torch.float32
        )
        buf_fourier = torch.zeros_like(fourier_template)
        buf_out = torch.empty_like(buf_r_noisy)

        def run_step() -> torch.Tensor:
            single_cond = self.single_conditioning.apply_transitions(s_proj, buf_fourier)
            return self.score_model(
                batch, buf_r_noisy, single_cond, pair_bias, cache=cache
            )

        # Reuse one side stream per device so cuBLAS workspace (~32 MiB/stream)
        # does not accumulate across PyTorch's 32-stream pool.
        if self._graph_stream is None or self._graph_stream.device != device:
            self._graph_stream = torch.cuda.Stream(device=device)
        stream = self._graph_stream

        # Isolate warmup/capture so CUDA graph creation does not shift the RNG stream.
        with (
            torch.cuda.device(device),
            torch.random.fork_rng(devices=[device], device_type="cuda"),
        ):
            # Warm up on the side stream so lazy allocator/cuBLAS init runs outside
            # graph capture.
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = run_step()
            torch.cuda.current_stream(device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                buf_out.copy_(run_step())

        def denoise_step(
            x_noisy: torch.Tensor, t_hat: float, fourier_step: torch.Tensor
        ) -> torch.Tensor:
            c_in = self.c_in(t_hat)
            c_skip = self.c_skip(t_hat)
            c_out = self.c_out(t_hat)
            buf_fourier.copy_(fourier_step)
            if chunk_n == num_samples:
                buf_r_noisy.copy_(c_in * x_noisy)
                graph.replay()
                r_update = buf_out
            else:
                # Copy each chunk out before the next replay overwrites buf_out.
                r_update = torch.empty_like(x_noisy)
                for st in range(0, num_samples, chunk_n):
                    end = st + chunk_n
                    buf_r_noisy.copy_(c_in * x_noisy[:, st:end])
                    graph.replay()
                    r_update[:, st:end].copy_(buf_out)
            return (c_skip * x_noisy + c_out * r_update) * cache.atom_mask_f

        return denoise_step
