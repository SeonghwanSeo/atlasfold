"""Dataset for Masked Language Model (MLM) training on protein sequences."""

import multiprocessing as mp
import random

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from atlaslm.alphabet import Alphabet


class TrainDataModule(LightningDataModule):
    """Lightning data module for AtlasLM masked language modeling.

    Parameters
    ----------
    dataset_path : str
        Hugging Face dataset repository ID or local Parquet dataset directory.
    subsets : list[str]
        Dataset configuration names to load (for example, uniref, mgnify, metaclust).
    weights : list[float]
        Sampling weights corresponding to subsets.
    train_batch_size : int
        Per-device training batch size in sequences.
    val_batch_size : int
        Per-device validation batch size in sequences.
    context_length : int
        Maximum token length per sequence including special tokens.
    attention_type : str
        Attention backend: sdpa or varlen_attn.
    pad_to_max : int, optional
        Fixed packed token length for varlen_attn collator.
    num_samples_per_epoch : int
        Number of sampled sequences per training epoch.
    num_workers : int, optional
        Number of DataLoader worker processes.
    seed : int, optional
        Base random seed for epoch sampling.
    """

    def __init__(
        self,
        dataset_path: str,
        subsets: list[str],
        weights: list[float],
        train_batch_size: int,
        val_batch_size: int,
        context_length: int,
        attention_type: str,
        num_samples_per_epoch: int,
        pad_to_max: int = 9_216,
        num_workers: int = 4,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if attention_type == "varlen_attn" and pad_to_max < context_length:
            raise ValueError(
                f"pad_to_max ({pad_to_max}) must be at least context_length "
                f"({context_length}) for varlen_attn."
            )
        self.alphabet: Alphabet = Alphabet()

        self.dataset_path: str = dataset_path
        self.subsets: list[str] = subsets
        self.weights: list[float] = weights
        self.train_batch_size: int = train_batch_size
        self.val_batch_size: int = val_batch_size
        self.context_length: int = context_length
        self.attn_type: str = attention_type
        self.pad_to_max: int = pad_to_max
        self.num_samples_per_epoch: int = num_samples_per_epoch
        self.num_workers: int = num_workers
        self.seed: int = seed

    def prepare_data(self) -> None:
        for subset in self.subsets:
            load_dataset(self.dataset_path, subset)

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit":
            self.train_ds = self.get_train_dataset()
            self.val_ds = self.get_val_dataset()
        elif stage == "val":
            self.val_ds = self.get_val_dataset()
        else:
            raise ValueError(f"Unknown stage: {stage}")

    def get_train_dataset(self) -> "MultiTrainDataset":
        return MultiTrainDataset(
            alphabet=self.alphabet,
            dataset_path=self.dataset_path,
            subsets=self.subsets,
            weights=self.weights,
            context_length=self.context_length,
            num_samples_per_epoch=self.num_samples_per_epoch,
            seed=self.seed,
        )

    def get_val_dataset(self) -> "MultiValDataset":
        return MultiValDataset(
            alphabet=self.alphabet,
            dataset_path=self.dataset_path,
            subsets=self.subsets,
            context_length=self.context_length,
        )

    def get_collator(self) -> "MLMCollator":
        if self.attn_type == "sdpa":
            return SimpleMLMCollator(self.alphabet, context_length=self.context_length)
        if self.attn_type == "varlen_attn":
            return PackedMLMCollator(self.alphabet, pad_to_max=self.pad_to_max)
        raise ValueError(f"Unknown attention type: {self.attn_type}")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.train_batch_size,
            collate_fn=self.get_collator(),
            num_workers=self.num_workers,
            drop_last=True,
            pin_memory=True,
            persistent_workers=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.val_batch_size,
            collate_fn=self.get_collator(),
            num_workers=self.num_workers,
            # Drop last to ensure all batches are the same size for validation.
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
        )


# ============================================================
# Datasets
# ============================================================
class MultiTrainDataset(Dataset):
    """Weighted cluster-sampling dataset spanning multiple protein corpora."""

    def __init__(
        self,
        alphabet: Alphabet,
        dataset_path: str,
        subsets: list[str],
        weights: list[float],
        context_length: int = 2048,
        num_samples_per_epoch: int = 100_000,
        seed: int = 42,
    ) -> None:
        self.alphabet: Alphabet = alphabet
        self.context_length: int = context_length
        self.num_samples_per_epoch: int = num_samples_per_epoch

        self.datasets: list[Dataset] = [
            load_dataset(dataset_path, subset, split="train") for subset in subsets
        ]
        self.dataset_sizes: list[int] = [len(ds) for ds in self.datasets]

        if weights is None:
            weights = [float(size) for size in self.dataset_sizes]
        self.weights: np.ndarray = np.array(weights) / np.sum(weights)
        self.seed = seed

        # Precompute sample indices for the epoch.
        self.ds_indices: np.ndarray
        self.sample_indices: np.ndarray
        self.epoch = mp.RawValue("i", -1)  # Shared value to track epoch across workers.
        self._epoch: int = -2
        self._sync_epoch()

    def __len__(self) -> int:
        return self.num_samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch.value = epoch
        self._sync_epoch()

    def _sync_epoch(self) -> None:
        epoch = self.epoch.value
        if epoch == self._epoch:
            return

        print("[Worker] Setting epoch to", epoch)
        self._epoch = epoch

        seed = self.seed * 10000 + epoch
        rng = np.random.default_rng(seed)
        self.ds_indices = rng.choice(
            len(self.datasets), size=self.num_samples_per_epoch, p=self.weights
        )
        self.sample_indices = np.empty(self.num_samples_per_epoch, dtype=np.int32)
        for i in range(len(self.datasets)):
            num_samples = np.sum(self.ds_indices == i)
            if num_samples > 0:
                self.sample_indices[self.ds_indices == i] = rng.integers(
                    0, self.dataset_sizes[i], size=num_samples
                )
        print(f"[Worker] Epoch {epoch}: Sampled {np.bincount(self.ds_indices)} sequences")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self._sync_epoch()
        rng = random.Random(f"{self.seed}_{self._epoch}_{index}")
        ds_i = int(self.ds_indices[index])
        cluster_idx = int(self.sample_indices[index])

        dataset = self.datasets[ds_i]
        seqs_in_cluster = dataset[cluster_idx]["sequence"].split(";")
        assert len(seqs_in_cluster) > 0, (
            f"Cluster at index {cluster_idx} in dataset {ds_i} is empty."
        )

        if len(seqs_in_cluster) == 1:
            seq = seqs_in_cluster[0]
        else:
            seq = rng.choice(seqs_in_cluster)
        seq = seq.replace("*", "")

        encoded = self.alphabet.encode(seq, add_special_tokens=True)
        pos_id = torch.arange(len(encoded), dtype=torch.int32)
        if len(encoded) > self.context_length:
            start_idx = rng.randint(0, len(encoded) - self.context_length)
            encoded = encoded[start_idx : start_idx + self.context_length]
            pos_id = pos_id[start_idx : start_idx + self.context_length]

        input_ids = torch.tensor(encoded, dtype=torch.long)
        pos_id = pos_id - pos_id[0]
        return {"input_ids": input_ids, "pos_id": pos_id}


class MultiValDataset(Dataset):
    """Concatenated validation dataset drawing the representative sequence per cluster."""

    def __init__(
        self,
        alphabet: Alphabet,
        dataset_path: str,
        subsets: list[str],
        context_length: int = 2048,
    ) -> None:
        self.alphabet: Alphabet = alphabet
        self.context_length: int = context_length

        datasets: list[Dataset] = [
            load_dataset(dataset_path, subset, split="test") for subset in subsets
        ]
        self.dataset: Dataset = concatenate_datasets(datasets)
        rng = np.random.default_rng(42)
        self.indices = rng.permutation(len(self.dataset))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[index])
        seqs_in_cluster = self.dataset[index]["sequence"].split(";")
        seq = seqs_in_cluster[0].replace("*", "")
        encoded = self.alphabet.encode(seq, add_special_tokens=True)
        pos_id = torch.arange(len(encoded), dtype=torch.int32)
        if len(encoded) > self.context_length:
            encoded = encoded[: self.context_length]
            pos_id = pos_id[: self.context_length]
        input_ids = torch.tensor(encoded, dtype=torch.long)
        return {"input_ids": input_ids, "pos_id": pos_id}


# ============================================================
# Collators
# ============================================================
class MLMCollator:
    """Collator for Masked Language Model (MLM) training on protein sequences."""

    def __init__(
        self,
        alphabet: Alphabet,
        mask_probability: float = 0.15,
    ) -> None:
        self.alphabet: Alphabet = alphabet
        self.mask_idx: int = self.alphabet.mask_idx
        self.bos_idx: int = self.alphabet.bos_idx
        self.eos_idx: int = self.alphabet.eos_idx
        self.pad_idx: int = self.alphabet.pad_idx
        self.mask_probability: float = mask_probability
        self.aa_indices: torch.Tensor = torch.tensor(
            self.alphabet.aa_idxs, dtype=torch.long
        )
        self.special_tokens: torch.Tensor = torch.tensor(
            [self.mask_idx, self.bos_idx, self.eos_idx, self.pad_idx], dtype=torch.long
        )

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch_size = len(batch)
        out = self.collect_seq(batch)
        out["batch_size"] = batch_size

        input_ids: torch.Tensor = out["input_ids"]
        labels = input_ids.clone()

        shape = input_ids.shape
        rand = torch.rand(shape)
        mask = (rand < self.mask_probability) & ~torch.isin(
            input_ids, self.special_tokens
        )

        # 80% MASK, 10% random amino acid, 10% original token.
        indices_mask = torch.bernoulli(torch.full(shape, 0.8)).bool() & mask
        indices_random = (
            torch.bernoulli(torch.full(shape, 0.5)).bool() & mask & ~indices_mask
        )

        if indices_mask.any():
            input_ids[indices_mask] = self.mask_idx
        if indices_random.any():
            num_random = int(indices_random.sum())
            random_words = torch.randint(
                low=0,
                high=len(self.alphabet.aa_idxs),
                size=(num_random,),
                dtype=torch.long,
            )
            input_ids[indices_random] = self.aa_indices[random_words]

        labels[~mask] = -100
        out["labels"] = labels
        return out

    def collect_seq(
        self,
        batch: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError("Sequence collection is not implemented in Collator.")


class SimpleMLMCollator(MLMCollator):
    """Collator that pads sequences to a fixed context length for SDPA."""

    def __init__(
        self,
        alphabet: Alphabet,
        mask_probability: float = 0.15,
        context_length: int = 1024,
    ) -> None:
        super().__init__(alphabet, mask_probability)
        self.max_length: int = context_length

    def collect_seq(
        self,
        batch: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        batch_max_len = max(item["input_ids"].shape[0] for item in batch)
        assert batch_max_len <= self.max_length, (
            f"Sequence length {batch_max_len} exceeds max_length {self.max_length}"
        )
        seq_len_max = self.max_length
        input_ids = torch.full((bsz, seq_len_max), self.pad_idx, dtype=torch.long)
        seq_id = torch.zeros((bsz, seq_len_max), dtype=torch.bool)
        for i, item in enumerate(batch):
            seq_len = item["input_ids"].shape[0]
            input_ids[i, :seq_len] = item["input_ids"]
            seq_id[i, :seq_len] = True
        return {"input_ids": input_ids, "seq_id": seq_id}


class PackedMLMCollator(MLMCollator):
    """Collator that packs variable-length sequences for varlen_attn."""

    def __init__(
        self,
        alphabet: Alphabet,
        mask_probability: float = 0.15,
        pad_to_max: int = 9216,
        pad_unit: int = 64,
    ) -> None:
        super().__init__(alphabet, mask_probability)
        self.pad_to_max: int = pad_to_max
        self.pad_unit: int = pad_unit

    def collect_seq(
        self,
        batch: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        input_ids: list[torch.Tensor] = []
        pos_ids: list[torch.Tensor] = []
        cu_seqlens: list[int] = [0]
        curr_total_len: int = 0

        for item in batch:
            ids, pos = item["input_ids"], item["pos_id"]
            seq_len = ids.shape[0]

            if curr_total_len + seq_len > self.pad_to_max:
                continue

            input_ids.append(ids)
            pos_ids.append(pos)
            curr_total_len += seq_len
            cu_seqlens.append(curr_total_len)

        num_padding: int = self.pad_to_max - curr_total_len
        while num_padding > 0:
            pad_length = min(num_padding, self.pad_unit)
            input_ids.append(torch.full((pad_length,), self.pad_idx, dtype=torch.long))
            pos_ids.append(torch.zeros(pad_length, dtype=torch.int32))
            curr_total_len += pad_length
            cu_seqlens.append(curr_total_len)
            num_padding -= pad_length

        # Keep max_seqlen >= 129 to avoid a PyTorch varlen_attn short-circuit guard
        # (`max_q <= 128 and ...`) that triggers per-rank torch.compile recompilations.
        return {
            "input_ids": torch.cat(input_ids, dim=0),
            "pos_id": torch.cat(pos_ids, dim=0),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
            "max_seqlen": max(129, *(t.shape[0] for t in input_ids)),
        }
