import argparse
import pathlib

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf

from atlaslm.train.dataset import TrainDataModule
from atlaslm.train.train_module import AtlasLMForMaskedLM, AtlasLMTrainConfig


def train(
    cfg: AtlasLMTrainConfig,
    resume_from_checkpoint: str | None = None,
) -> None:
    """Train an AtlasLM model with the masked language modeling objective.

    Parameters
    ----------
    cfg : AtlasLMTrainConfig
        Structured training configuration.
    resume_from_checkpoint : str | None, optional
        Optional Lightning checkpoint path to resume training from.
    """
    out_dir = pathlib.Path(cfg.output_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(cfg.seed, workers=True)

    trainer_cfg = cfg.trainer
    world_size = trainer_cfg.devices * trainer_cfg.num_nodes
    micro_batch_size = cfg.train_batch_size * world_size

    if trainer_cfg.accumulate_grad_batches is None:
        if cfg.global_batch_size % micro_batch_size != 0:
            raise ValueError(
                f"global_batch_size ({cfg.global_batch_size}) must be divisible by "
                f"train_batch_size * world_size ({micro_batch_size})."
            )
        trainer_cfg.accumulate_grad_batches = cfg.global_batch_size // micro_batch_size
    if trainer_cfg.accumulate_grad_batches < 1:
        raise ValueError(
            f"accumulate_grad_batches must be at least 1, got "
            f"{trainer_cfg.accumulate_grad_batches}."
        )

    csv_logger = CSVLogger(
        save_dir=str(out_dir),
        name="csv_logs",
        flush_logs_every_n_steps=trainer_cfg.log_every_n_steps,
    )
    wandb_logger = None
    if cfg.use_wandb:
        wandb_logger = WandbLogger(
            project=cfg.wandb_project,
            name=cfg.run_name,
            save_dir=str(out_dir),
            config=OmegaConf.to_container(OmegaConf.structured(cfg)),
        )
        loggers = [wandb_logger, csv_logger]
    else:
        loggers = [csv_logger]

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=out_dir / "checkpoints",
            filename="checkpoint-{step:09d}",
            save_top_k=-1,
            save_last=True,
            every_n_train_steps=trainer_cfg.checkpoint_every_n_steps,
        ),
    ]

    strategy = (
        DDPStrategy(gradient_as_bucket_view=True)
        if trainer_cfg.strategy == "ddp"
        else trainer_cfg.strategy
    )

    trainer = pl.Trainer(
        logger=loggers,
        callbacks=callbacks,
        devices=trainer_cfg.devices,
        num_nodes=trainer_cfg.num_nodes,
        max_steps=trainer_cfg.max_steps,
        accelerator=trainer_cfg.accelerator,
        strategy=strategy,
        precision=trainer_cfg.precision,
        val_check_interval=trainer_cfg.val_check_interval,
        accumulate_grad_batches=trainer_cfg.accumulate_grad_batches,
        gradient_clip_val=trainer_cfg.gradient_clip_val,
        enable_progress_bar=trainer_cfg.enable_progress_bar,
        log_every_n_steps=trainer_cfg.log_every_n_steps,
    )
    if trainer.is_global_zero:
        print("Training Configuration:")
        print(OmegaConf.to_yaml(OmegaConf.structured(cfg)))
        config_out = out_dir / "train_config.yaml"
        OmegaConf.save(OmegaConf.structured(cfg), config_out)
        if wandb_logger is not None:
            wandb_logger.experiment.save(str(config_out))

    model_module = AtlasLMForMaskedLM(cfg)

    data_cfg = cfg.data
    num_samples_per_epoch = data_cfg.num_batches_per_epoch * cfg.global_batch_size
    datamodule = TrainDataModule(
        dataset_path=data_cfg.path,
        subsets=data_cfg.subsets,
        weights=data_cfg.train_weights,
        train_batch_size=cfg.train_batch_size,
        val_batch_size=cfg.val_batch_size,
        context_length=cfg.context_length,
        attention_type=cfg.attn_type,
        pad_to_max=cfg.pad_to_max,
        num_samples_per_epoch=num_samples_per_epoch,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    trainer.fit(
        model_module,
        datamodule=datamodule,
        ckpt_path=resume_from_checkpoint,
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser(description="Train AtlasLM model")
    parser.add_argument(
        "config",
        type=str,
        help="Path to the configuration file for training",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from",
    )
    args = parser.parse_args()

    config = OmegaConf.merge(
        OmegaConf.structured(AtlasLMTrainConfig),
        OmegaConf.load(args.config),
    )
    config: AtlasLMTrainConfig = OmegaConf.to_object(config)

    train(config, args.resume_from_checkpoint)
