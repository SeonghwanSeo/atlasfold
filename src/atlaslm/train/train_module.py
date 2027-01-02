import dataclasses
import gc

import lightning.pytorch as pl
import torch
from omegaconf import OmegaConf

from atlaslm.pretrained import MODEL_CONFIG_MAP, MODEL_CONFIGS, get_model_name
from atlaslm.train.init import init_model_weights
from atlaslm.train.model_train import AtlasLMForTrain
from atlaslm.train.scheduler import get_scheduler


@dataclasses.dataclass(kw_only=True)
class TrainerConfig:
    devices: int = 1
    num_nodes: int = 1
    max_steps: int = 1_500_000
    accelerator: str = "gpu"
    strategy: str = "auto"
    precision: str = "bf16-mixed"
    val_check_interval: float | int = 1.0
    gradient_clip_val: float = 1.0
    log_every_n_steps: int = 100
    checkpoint_every_n_steps: int = 10_000
    enable_progress_bar: bool = True
    accumulate_grad_batches: int | None = None


@dataclasses.dataclass(kw_only=True)
class DataConfig:
    path: str
    subsets: list[str]
    train_weights: list[float]
    num_batches_per_epoch: int = 10_000


@dataclasses.dataclass(kw_only=True)
class OptimizerConfig:
    lr: float = 4e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    lr_warmup_steps: int = 5_000
    lr_decay_steps: int = 0
    min_lr_ratio: float = 0.1
    decay_type: str = "linear"


@dataclasses.dataclass(kw_only=True)
class AtlasLMTrainConfig:
    data: DataConfig
    opt: OptimizerConfig
    trainer: TrainerConfig

    run_name: str = "atlaslm"
    output_dir: str = "./result"
    model_name: str = "atlaslm-3b"
    seed: int = 42
    context_length: int = 512
    pad_to_max: int = 9_216
    train_batch_size: int = 64
    val_batch_size: int = 64
    global_batch_size: int = 8_192
    num_workers: int = 8

    pretrained: str | None = None
    attn_type: str = "varlen_attn"
    compile: bool = False

    use_wandb: bool = True
    wandb_project: str = "AtlasLM"


class AtlasLMForMaskedLM(pl.LightningModule):
    """LightningModule wrapper for AtlasLM masked language modeling."""

    def __init__(self, cfg: AtlasLMTrainConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(OmegaConf.to_container(OmegaConf.structured(cfg)))

        self.model: AtlasLMForTrain = self.get_model(cfg.model_name, cfg.attn_type)
        if cfg.pretrained is not None:
            state_dict = torch.load(
                cfg.pretrained, map_location="cpu", weights_only=False
            )
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            for prefix in ("model._orig_mod.", "model."):
                if state_dict and all(key.startswith(prefix) for key in state_dict):
                    state_dict = {
                        key[len(prefix) :]: value for key, value in state_dict.items()
                    }
                    break
            self.model.load_state_dict(state_dict, strict=True)
        else:
            init_model_weights(self.model)

        if cfg.compile:
            if cfg.attn_type == "sdpa":
                self.model = torch.compile(
                    self.model,
                    mode="max-autotune",
                    dynamic=False,
                    fullgraph=False,
                )
            elif cfg.attn_type == "varlen_attn":
                self.model = torch.compile(
                    self.model,
                    mode="max-autotune-no-cudagraphs",
                    dynamic=True,
                    fullgraph=False,
                )
            else:
                raise ValueError(f"Unsupported attn_type: {cfg.attn_type}")

        self.loss_fn = torch.nn.CrossEntropyLoss()

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        state_dict = checkpoint["state_dict"]
        new_state_dict = {}
        prefix = "model."
        orig_prefix = "model._orig_mod."
        for k, v in state_dict.items():
            if k.startswith(orig_prefix):
                k = k.replace(orig_prefix, prefix, 1)
            new_state_dict[k] = v
        checkpoint["state_dict"] = new_state_dict

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        state_dict = checkpoint["state_dict"]
        is_compiled = self.cfg.compile

        new_state_dict = {}
        prefix = "model."
        orig_prefix = "model._orig_mod."
        for k, v in state_dict.items():
            if is_compiled:
                if k.startswith(prefix) and not k.startswith(orig_prefix):
                    k = k.replace(prefix, orig_prefix, 1)
            elif k.startswith(orig_prefix):
                k = k.replace(orig_prefix, prefix, 1)
            new_state_dict[k] = v
        checkpoint["state_dict"] = new_state_dict

    @classmethod
    def get_model(cls, model_name: str, attn_type: str) -> AtlasLMForTrain:
        """Instantiate an AtlasLMForTrain model from a registered model name."""
        resolved_name = get_model_name(model_name)
        config_name = MODEL_CONFIG_MAP[resolved_name]
        model_cfg = MODEL_CONFIGS[config_name]
        return AtlasLMForTrain(
            d_model=model_cfg.d_model,
            n_heads=model_cfg.n_heads,
            n_layers=model_cfg.n_layers,
            attn_type=attn_type,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        labels = batch["labels"]
        logits = self.model(batch)
        return self.loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss = self(batch)
        batch_size = batch["batch_size"]
        self.log(
            "train/loss", loss, prog_bar=True, sync_dist=False, batch_size=batch_size
        )
        return loss

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss = self(batch)
        perplexity = torch.exp(loss)
        batch_size = batch["batch_size"]
        self.log("val/loss", loss, sync_dist=True, batch_size=batch_size)
        self.log("val/perplexity", perplexity, sync_dist=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self) -> dict:
        opt_cfg = self.cfg.opt
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg.lr,
            betas=opt_cfg.betas,
            eps=opt_cfg.eps,
            weight_decay=opt_cfg.weight_decay,
        )
        scheduler = get_scheduler(
            optimizer,
            total_steps=self.trainer.max_steps,
            warmup_steps=opt_cfg.lr_warmup_steps,
            decay_steps=opt_cfg.lr_decay_steps,
            min_lr_ratio=opt_cfg.min_lr_ratio,
            decay_type=opt_cfg.decay_type,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    # Synchronize epoch at multiple hooks so freshly spawned workers see it.
    def set_epoch_for_dataset(self, epoch: int) -> None:
        self.trainer.datamodule.train_ds.set_epoch(epoch)

    def on_fit_start(self) -> None:
        epoch = self.trainer.current_epoch
        print(f"Setting epoch for dataset at the start of fit: {epoch}")
        self.set_epoch_for_dataset(epoch)

    def on_train_start(self) -> None:
        epoch = self.trainer.current_epoch
        print(f"Setting epoch for dataset at the start of train: {epoch}")
        self.set_epoch_for_dataset(epoch)
        gc.collect()
        torch.cuda.empty_cache()

    def on_train_epoch_start(self) -> None:
        epoch = self.trainer.current_epoch
        print(f"Setting epoch for dataset at the start of train epoch: {epoch}")
        self.set_epoch_for_dataset(epoch)

    def on_train_epoch_end(self) -> None:
        epoch = self.trainer.current_epoch + 1
        print(f"Setting epoch for dataset at the end of train epoch: {epoch}")
        self.set_epoch_for_dataset(epoch)
