# AtlasLM and AtlasFold datasets

The AtlasLM pretraining sequence datasets are distributed on Hugging Face at [`SeonghwanSeo/atlaslm`](https://huggingface.co/datasets/SeonghwanSeo/atlaslm).
The processed AtlasFold monomer and multimer structural datasets are distributed from the [AtlasFold structural-data folder](https://drive.google.com/drive/folders/1EiRTKSUL3iD_MQ_0qmj5Sb-2KMh-3kmS).

## Sequence datasets

The [`SeonghwanSeo/atlaslm`](https://huggingface.co/datasets/SeonghwanSeo/atlaslm) repository distributes 70%-identity clustered protein sequence corpora with `train` and `test` splits:

| Subset | Source release | Sequences | 70%-identity clusters | Test clusters |
| --- | --- | ---: | ---: | ---: |
| `uniref` | UniRef90 `2026_01` | 188M | 83M | 25,000 |
| `mgnify` | MGnify `2024_04` | 727M | 375M | 25,000 |
| `metaclust` | MetaClust `nr90` | 644M | 400M | 25,000 |

Each row represents one 70%-identity sequence cluster with three string columns: `rep_id`, `member_id`, and `sequence`, where cluster members and their sequences are delimited by `;`.
`scripts/train_lm.py` loads the `train` and `test` splits directly through Hugging Face `datasets` from `SeonghwanSeo/atlaslm` or a local copy of the repository.

## Structural datasets

| Directory | Description | Entries |
| --- | --- | ---: |
| `rcsb` | Experimentally determined monomer chains from the RCSB Protein Data Bank | 490,703 |
| `disordered_pdb_af2` | AlphaFold2-predicted monomer distillation structures derived from disordered-PDB sequences | 11,828 |
| `disordered_pdb_esm` | ESMFold-predicted monomer distillation structures derived from disordered-PDB sequences | 59,181 |
| `mgnify_long` | Long MGnify monomer distillation structures | 16,099,404 |
| `mgnify_short` | Short MGnify monomer distillation structures | 430,418 |
| `cameo_val` | CAMEO monomer validation targets | 362 |
| `rcsb_multimer` | Experimentally determined protein complexes from the RCSB Protein Data Bank | 177,363 complexes |
| `disordered_pdb_afm` | AlphaFold-Multimer-predicted multimer distillation structures | 29,431 complexes |
| `rcsb_multimer_val` | Protein-complex validation targets | 512 complexes |

Multimer complexes can provide multiple effective samples through chain and interface sampling.
`rcsb_multimer` provides 1,125,363 effective samples and `disordered_pdb_afm` provides 176,472 effective samples.

`disordered_pdb_esm` records an intermediate monomer dataset used during early development.
The released final monomer stage configurations use `disordered_pdb_af2`.

### Directory layout

```text
atlasfold_data/
├── cameo_val/
├── disordered_pdb_af2/
├── disordered_pdb_afm/
├── disordered_pdb_esm/
├── mgnify_long/
├── mgnify_short/
├── rcsb/
├── rcsb_multimer/
└── rcsb_multimer_val/
```

Each dataset directory contains a `manifest.msgpack` metadata file and a `structure.lmdb/` structure database.
Some datasets also include sequence files, cluster assignments, preprocessing metadata, or template resources.
`rcsb_multimer` includes `template.lmdb/`, `template_mapping.lmdb/`, and `template_manifest.msgpack` for template-based training.

### Training configuration

Set `train.data.data_root` to the extracted root:

```yaml
train:
  data:
    data_root: /path/to/atlasfold_data
```

The released monomer configurations use `rcsb`, `disordered_pdb_af2`, `mgnify_long`, and `mgnify_short`, with `cameo_val` for validation.
The multimer configurations use `rcsb_multimer`, `disordered_pdb_afm`, `mgnify_long`, and `mgnify_short`, with `rcsb_multimer_val` for validation.
Exact sampling weights differ by stage and are recorded in `configs/monomer/` and `configs/multimer/`.

### Preprocessing

The repository contains preprocessing workflows under `scripts/preprocess/` and `scripts/preprocess_multimer/`.
Follow the README in each source directory and execute its numbered scripts in order.
These scripts document how RCSB, distillation, validation, and template resources were converted to the released LMDB format.

## Data terms

The AtlasFold source code, model weights, and released datasets are distributed under the MIT License.
Underlying source records may remain subject to their original providers' terms; consult UniRef/UniProt (CC BY 4.0), MGnify (CC0 1.0), MetaClust, RCSB PDB, AlphaFold, ESMFold, and other upstream data providers before redistribution or commercial use.
