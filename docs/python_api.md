# AtlasFold Python API

See the [inference guide](inference.md) for installation, CLI usage, and output files.
The Python API provides monomer and multimer runners for single-target, streaming, and batched prediction.

## Loading a model and runner

`load_model()` downloads published weights when necessary and returns a model on the requested device.
`get_runner()` accepts either a loaded pretrained model or a compatible fine-tuned model instance and returns the matching runner.

| Model | Accepted names | Runner |
| --- | --- | --- |
| AtlasFold | `atlasfold`, `atlasfold-260703` | `FoldingRunner` |
| AtlasFold-Multimer | `atlasfold-m`, `atlasfold-m-260725` | `MultimerFoldingRunner` |

```python
from atlasfold.pretrained import get_runner, load_model

model = load_model("atlasfold", device="cuda", kernel="auto")
runner = get_runner(model)
```

If `device` is omitted, AtlasFold uses CPU.
Use `cache_dir` to choose the download cache, `model_path` to load local AtlasFold weights, and `lm_path` to load local AtlasLM weights.
A local `model_path` must match the architecture selected by `model_name`.

The CLI chooses CUDA automatically when available, whereas the Python `load_model()` API defaults to CPU.
Pass `device="cuda"` explicitly for GPU inference.

Set `kernel` to one of `"auto"`, `"torch"`, `"triton"`, or `"cuequiv"` when calling `load_model()` to select the triangle operation backend.
The default is `auto`, which selects the first installed backend on CUDA in this order: Triton, cuEquivariance, then native Torch.
Other devices use Torch.
Triton is the preferred inference backend and requires CUDA with BF16/FP16 inputs or autocast; it does not support training.
The runners enable BF16 autocast on CUDA.
The CLI provides the same selection through `--kernel`, for example `--kernel triton`.

To use cuEquivariance explicitly after installing the [optional packages](inference.md#installation), select "cuequiv".

`AtlasFold.from_pretrained()` and `AtlasFold_Multimer.from_pretrained()` only construct and load a model; they do not perform automatic kernel selection.
Prefer `load_model()` for inference.
If a model is constructed directly or loaded through `from_pretrained()`, it uses the Torch backend unless `set_kernel_backend()` is called explicitly:

```python
from atlasfold.model import AtlasFold

model = AtlasFold.from_pretrained("atlasfold", device="cuda")
model.set_kernel_backend("auto")  # auto | torch | triton | cuequiv
```


Custom models can be passed directly without going through `load_model()` again:

```python
custom_model.eval()
runner = get_runner(custom_model)
```

## Single-target prediction

### Monomer

Call `fold()` with a target name and one amino-acid sequence:

```python
from atlasfold.pretrained import get_runner, load_model

runner = get_runner(load_model("atlasfold", device="cuda"))
result = runner.fold(
    "protein_a",
    "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPD",
    num_samples=5,
    seeds=[1, 2],
)

print(result.best_key)  # (seed, sample_index)
print(result.best.avg_plddt, result.best.ptm)
```

### Multimer

Call `fold()` with one sequence per chain.
Chain order is preserved in the output, and repeated sequences represent repeated copies in a homomer.

```python
from atlasfold.pretrained import get_runner, load_model

runner = get_runner(load_model("atlasfold-m", device="cuda"))
result = runner.fold(
    "complex_a",
    ["MKTAYIAKQRQISFVKSHFS", "GGHVDHGKSTTTGHLIYK"],
    num_samples=5,
    seeds=[1, 2],
)

print(result.best.iptm, result.best.ptm)
print(result.best.confidence_scores["complex"])
```

The Python multimer API requires pre-split chain sequences and does not split strings on `:`.
Colon-delimited chains are supported only by the FASTA input used by the multimer CLI.

### Multimer templates

With the optional `template` extra installed, you can search for templates per chain from sequences or A3M files before calling the runner:

```python
from atlasfold.data.template_search import TemplateSearch

chains = ["MKTAYIAKQRQISFVKSHFS", "GGHVDHGKSTTTGHLIYK"]
search = TemplateSearch()
templates = {
    "A": search.search(chains[0]),
    "B": search.search(chains[1]),
}
result = runner.fold("complex_a", chains, templates=templates)
```

To search with an A3M file, pass `msa="a.a3m"` to `search.search(sequence, msa="a.a3m")`.
Reuse the `TemplateSearch` instance across chains and targets to share the loaded database and cached results.
See [Multimer templates](inference.md#multimer-templates) for A3M requirements and offline database options.

You can also pass local mmCIF files directly with `TemplateInput`:

```python
from atlasfold.runner_multimer import TemplateInput

chains = ["MKTAYIAKQRQISFVKSHFS", "GGHVDHGKSTTTGHLIYK"]
template = TemplateInput(path="reference.cif")
templates = {"A": [template]}
result = runner.fold("complex_a", chains, templates=templates)
```

Omit `query_indices` and `template_indices` for automatic alignment, or provide both to specify the zero-based residue mapping explicitly.
For multi-chain mmCIF files, pass the template author chain ID as `chain_id`.

## Inputs

Monomer iterators accept `FoldingInput` objects or equivalent `(name, sequence)` tuples:

```python
from atlasfold.runner import FoldingInput

monomer_inputs = [
    FoldingInput("protein_a", "MKTAYIAKQRQISFVKSHFS"),
    ("protein_b", "GILGYTEHQVVSSDFQKAA"),
]
```

Multimer iterators accept `MultimerInput` objects, `(name, chains)` tuples, or `(name, chains, templates)` tuples.
The `templates` field defaults to `None`.
This example uses the [templates defined above](#multimer-templates) for `complex_a` only.

```python
from atlasfold.runner_multimer import MultimerInput

multimer_inputs = [
    MultimerInput("complex_a", chains, templates=templates),
    ("complex_b", ["GILGYTEH", "QQLLQYFQ"]),
]
for prediction in runner.fold_iter(multimer_inputs):
    print(prediction.name, prediction.best.iptm)
```

The runners remove sequence whitespace, convert residues to uppercase, and replace nonstandard residues with `X` while emitting a warning.
Empty monomer sequences and empty multimer chains raise `ValueError`.

## Batched inference

Both runners expose three execution methods:

| Method | Use |
| --- | --- |
| `fold()` | Return one target result. |
| `fold_iter()` | Stream one target result at a time without exposing model batch boundaries. |
| `fold_iter_batch()` | Yield one list of target results for each model batch. |

`fold_iter()` is the usual choice for processing many targets because outputs can be consumed and saved incrementally:

```python
from atlasfold.pretrained import get_runner, load_model
from atlasfold.runner import FoldingInput

runner = get_runner(load_model("atlasfold", device="cuda"))
inputs = [
    FoldingInput("protein_a", "MKTAYIAKQRQISFVKSHFS"),
    FoldingInput("protein_b", "GILGYTEHQVVSSDFQKAA"),
    FoldingInput("protein_c", "MQDRVKRPMNAFIVWSRDQRRKMALEN"),
]

for result in runner.fold_iter(inputs, max_tokens_per_batch=1024):
    result_path = f"{result.name}.cif"
    with open(result_path, "w") as handle:
        handle.write(result.best.to_mmcif())
```

Use `fold_iter_batch()` when downstream work needs the actual model batches:

```python
for batch_results in runner.fold_iter_batch(inputs, max_tokens_per_batch=1024):
    print([result.name for result in batch_results])
```

### Length bucketing and token budget

Targets are assigned to the smallest length bucket that can contain them and only targets in the same bucket are batched together.
`max_tokens_per_batch` controls the batch size as `max(1, max_tokens_per_batch // bucket_length)`; it is a batching budget rather than a maximum supported sequence length.

The default buckets cover common lengths from 32 through 2048 residues, and longer inputs use buckets rounded up to a multiple of 128.
Custom `length_buckets` are sorted and deduplicated, must contain positive values, and must include a bucket large enough for every input.

Bucketing can change output order.
Match outputs by `result.name` instead of zipping an iterator with the original input list.

If CUDA runs out of memory during multi-target inference, reduce `max_tokens_per_batch`.
A target larger than the token budget still runs by itself, so for a single large target also consider reducing `num_samples` or the diffusion `chunk_size`.

## Inference options

The Python runner options and defaults are:

| Argument | Monomer default | Multimer default | Description |
| --- | --- | --- | --- |
| `num_samples` | `5` | `5` | Number of diffusion samples generated for each seed. |
| `seeds` | `[1]` | `[1]` | One integer seed or a sequence of seeds. |
| `num_recycles` | `4` | `10` | Number of recycling iterations. |
| `mlm_prob` | `0.15` | `0.20` | Probability of masking LM input residues during inference. |
| `sampling_config` | Length-dependent | 200 diffusion steps | Optional `SamplingConfig` override. |
| `fast` | `False` | `False` | Enable TF32 float32 matrix multiplication precision during diffusion sampling for faster inference with minor numerical differences. |
| `length_buckets` | Automatic | Automatic | Optional explicit residue-length buckets. |
| `max_tokens_per_batch` | `1024` | `1024` | Bucketed token budget accepted by iterator methods. |
| `return_distogram` | `False` | `False` | Return raw distogram logits and boundaries. |

These options apply to `fold()` and the iterator methods as indicated; model loading and output-file options are handled separately in the Python API.

### Seeds and samples

See [Sampling](inference.md#sampling) for seed behavior and predictions per seed.
Python results are keyed by `(seed, sample_index)`.

Inference runs inside a forked Torch RNG context.
Reusing the same model, input, seed, and options reproduces the same random choices without advancing the caller's Torch RNG state.

### Diffusion configuration

When `sampling_config` is omitted, the runner uses the default [diffusion schedule](inference.md#diffusion-configuration).

Pass `SamplingConfig` to override the diffusion schedule.
`chunk_size` controls how many diffusion samples pass through the score model at once; lowering it can reduce peak memory when `num_samples` is large.

```python
from atlasfold.model import SamplingConfig

sampling_config = SamplingConfig(num_steps=50, chunk_size=5)
result = runner.fold(
    "protein_a",
    "MKTAYIAKQRQISFVKSHFS",
    num_samples=8,
    sampling_config=sampling_config,
)
```

The remaining `SamplingConfig` fields expose the diffusion noise schedule and solver parameters.
Change them only when reproducing an evaluated sampling configuration.

## Results and ranking

`FoldingOutput` and `MultimerFoldingOutput` share the following target-level interface:

| Attribute | Description |
| --- | --- |
| `name` | Target name. |
| `length` | Number of residues in the target. |
| `outputs` | All predicted structures keyed by `(seed, sample_index)`. |
| `ranking` | Sample keys ordered from best to worst. |
| `best_key` | Key of the highest-ranked sample. |
| `best` | Highest-ranked structure object. |
| `distogram_logits` | Raw distogram logits keyed by seed when requested. |
| `distogram_boundaries` | Shared distogram bin boundaries when requested. |

Monomer samples are `ProteinOutput` objects containing coordinates, per-residue pLDDT, PAE, and pTM.

Multimer samples are `ProteinMultimerOutput` objects that additionally contain PDE, ipTM, fraction disordered, per-chain pTM, and pairwise interface ipTM.
The `confidence_scores` property groups values under `complex`, `chains`, and `interfaces`.
See [Confidence and ranking](inference.md#confidence-and-ranking) for score definitions, scales, and ranking rules.

```python
for key in result.ranking:
    sample = result.outputs[key]
    print(key, sample.ranking_score)
```

## Saving structures and confidence data

Every sample supports `to_mmcif()` and `to_pdb()`.
These methods return text and do not write to disk themselves.

```python
best = result.best

with open(f"{result.name}.cif", "w") as handle:
    handle.write(best.to_mmcif())

confidence = best.confidence_scores
```

The Python API keeps confidence arrays as NumPy values on each sample.
Monomer samples expose `plddt` with shape `(L,)` and `pae` with shape `(L, L)`; multimer samples additionally expose `pde` with shape `(L, L)`.
See [Confidence and ranking](inference.md#confidence-and-ranking) for array units and score scales.
Scalar scores are available as properties or through `confidence_scores`.

## Distogram output

Distogram output is disabled by default because its memory use grows quadratically with sequence length.
Enable it only when raw distance-bin logits are needed:

```python
result = runner.fold(
    "protein_a",
    "MKTAYIAKQRQISFVKSHFS",
    seeds=[1, 2],
    return_distogram=True,
)

seed_1_logits = result.distogram_logits[1]
boundaries = result.distogram_boundaries
```

Distogram logits are stored once per seed because they come from the folding trunk, while coordinates and confidence arrays are stored for every diffusion sample.
