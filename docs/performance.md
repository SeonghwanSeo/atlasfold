# AtlasFold inference performance

This guide reports inference memory and runtime measurements for AtlasFold and AtlasFold-M.
These are profiling results rather than minimum hardware guarantees; device architecture, software versions, sequence composition, and inference options can change resource use.
For the original manuscript measurements (NVIDIA B200, cuEquivariance 0.10.0), see the [v1.0.0 performance guide](https://github.com/SeonghwanSeo/atlasfold/blob/v1.0.0/docs/performance.md).

## Profiling environment

All measurements were collected on one NVIDIA H100 SXM 80GB GPU with CUDA 12.8, PyTorch 2.10.0, Triton 3.6.0, and the default `triton` triangle kernel backend (AtlasLM in BF16).
Each runtime is the median of three end-to-end runner calls after one warmup run, excluding file I/O.
Default mode uses `highest` FP32 matmul precision throughout; fast mode (`--fast` / `fast=True`) enables TF32 during diffusion sampling.

AtlasFold uses four recycles and its length-dependent 20/30/100-step diffusion schedule.
AtlasFold-M uses five samples, 10 recycles, and 200 diffusion steps on two-chain complexes without templates.

## Peak GPU memory

Peak allocated GPU memory (GiB) for five unbatched samples; fast mode is within 0.1 GiB.

| Total residues | AtlasFold | AtlasFold-M |
| ---: | ---: | ---: |
| 32 | 6.74 | — |
| 64 | 6.77 | — |
| 128 | 6.85 | — |
| 192 | 7.02 | — |
| 256 | 7.25 | 7.37 |
| 384 | 7.91 | 8.11 |
| 512 | 8.83 | 9.13 |
| 640 | 10.00 | 10.44 |
| 768 | 11.43 | 12.05 |
| 896 | 13.11 | 13.93 |
| 1,024 | 15.05 | 16.11 |
| 1,280 | 19.71 | 21.33 |
| 1,536 | 25.39 | 27.70 |
| 1,792 | 32.10 | 35.22 |
| 2,048 | 39.84 | 43.89 |

To reduce memory, lower `max_tokens_per_batch` for multi-target jobs, or lower `num_samples` or diffusion `chunk_size` for a single large target; see the [Python API](python_api.md#length-bucketing-and-token-budget).

## Monomer runtime

Unbatched runtime in seconds per sequence (the CLI defaults to five samples per seed).

| Length | One sample (default) | One sample (fast) | Five samples (default) | Five samples (fast) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.61 | 0.60 | 0.65 | 0.62 |
| 64 | 0.63 | 0.61 | 0.68 | 0.65 |
| 128 | 0.64 | 0.61 | 0.74 | 0.66 |
| 192 | 0.66 | 0.63 | 0.83 | 0.72 |
| 256 | 0.76 | 0.72 | 0.98 | 0.84 |
| 384 | 1.39 | 1.33 | 1.79 | 1.58 |
| 512 | 2.22 | 2.15 | 2.83 | 2.51 |
| 640 | 3.65 | 3.49 | 4.70 | 4.20 |
| 768 | 5.24 | 5.05 | 6.63 | 6.01 |
| 896 | 7.54 | 7.32 | 9.30 | 8.59 |
| 1,024 | 9.79 | 9.54 | 11.87 | 11.10 |
| 1,280 | 18.10 | 17.22 | 25.99 | 22.54 |
| 1,536 | 27.42 | 26.30 | 37.50 | 33.45 |
| 1,792 | 39.15 | 37.91 | 51.97 | 47.22 |
| 2,048 | 54.39 | 52.95 | 69.95 | 64.77 |

## Multimer runtime

Unbatched runtime in seconds per complex for five samples.

| Total residues | Five samples (default) | Five samples (fast) |
| ---: | ---: | ---: |
| 256 | 4.55 | 3.32 |
| 384 | 7.53 | 5.55 |
| 512 | 10.62 | 8.28 |
| 640 | 15.43 | 12.35 |
| 768 | 20.90 | 17.04 |
| 896 | 27.74 | 23.38 |
| 1,024 | 34.34 | 29.63 |
| 1,280 | 54.33 | 47.39 |
| 1,536 | 78.37 | 70.27 |
| 1,792 | 108.45 | 99.12 |
| 2,048 | 146.46 | 136.12 |

## Batched inference

Throughput for five samples across `max_tokens_per_batch` budgets of 1,024 (default), 2,048, and 4,096, with gain measured relative to unbatched inference in the same mode.
See [Batched inference](python_api.md#batched-inference) for API usage and token-budget details.

### Monomer batched inference

| Length | Mode | Unbatched | 1,024 tokens | 2,048 tokens | 4,096 tokens | Gain (4,096) | Peak memory (4,096) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Default | 1.46 seq/s | 8.91 seq/s | 9.51 seq/s | 9.93 seq/s | 6.8× | 10.82 GiB |
| 64 | Fast | 1.53 seq/s | 12.13 seq/s | 13.02 seq/s | 13.59 seq/s | 8.9× | 10.82 GiB |
| 128 | Default | 1.35 seq/s | 3.59 seq/s | 3.78 seq/s | 3.95 seq/s | 2.9× | 11.34 GiB |
| 128 | Fast | 1.53 seq/s | 4.54 seq/s | 4.85 seq/s | 5.05 seq/s | 3.3× | 11.34 GiB |
| 256 | Default | 1.02 seq/s | 1.28 seq/s | 1.34 seq/s | 1.38 seq/s | 1.4× | 15.45 GiB |
| 256 | Fast | 1.18 seq/s | 1.51 seq/s | 1.59 seq/s | 1.64 seq/s | 1.4× | 15.45 GiB |
| 512 | Default | 0.35 seq/s | 0.38 seq/s | 0.39 seq/s | 0.40 seq/s | 1.1× | 23.67 GiB |
| 512 | Fast | 0.40 seq/s | 0.42 seq/s | 0.44 seq/s | 0.44 seq/s | 1.1× | 23.67 GiB |

### Multimer batched inference

| Total residues | Mode | Unbatched | 1,024 tokens | 2,048 tokens | 4,096 tokens | Gain (4,096) | Peak memory (4,096) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | Default | 0.220 complexes/s | 0.270 complexes/s | 0.279 complexes/s | 0.285 complexes/s | 1.3× | 16.51 GiB |
| 256 | Fast | 0.301 complexes/s | 0.375 complexes/s | 0.390 complexes/s | 0.397 complexes/s | 1.3× | 16.51 GiB |
| 512 | Default | 0.094 complexes/s | 0.100 complexes/s | 0.102 complexes/s | 0.104 complexes/s | 1.1× | 25.72 GiB |
| 512 | Fast | 0.121 complexes/s | 0.127 complexes/s | 0.131 complexes/s | 0.132 complexes/s | 1.1× | 25.72 GiB |
