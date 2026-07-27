"""
GRN planner training script.

Hydra is used to load and compose the main configuration file
(conf/config.yaml) and its sub-configurations. The script initializes
WrappedAnnDataModule with cfg.data, creates OrderPredModule, configures
callbacks and loggers, and runs trainer.fit().

Usage:
    # Use the default configuration.
    python train.py

    # Switch the data split strategy.
    python train.py data/splitter=cell_type_transfer_task

    # Override configuration values.
    python train.py training.batch_size=32 model.hidden_dim=256
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

torch.set_float32_matmul_precision('medium') 

_PLANNER_DIR = Path(__file__).parent
_PROJECT_ROOT = _PLANNER_DIR.parent.parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from d2r2.planner.src.datamodules.wrapped_anndata import WrappedAnnDataModule
from d2r2.planner.src.models.order_pred_module import OrderPredModule


def build_callbacks(cfg: DictConfig):
    """Build Lightning callbacks from the configuration."""
    callbacks = []

    if "model_checkpoint" in cfg.callbacks:
        ckpt_cfg = cfg.callbacks.model_checkpoint
        callbacks.append(
            ModelCheckpoint(
                dirpath=ckpt_cfg.dirpath,
                filename=ckpt_cfg.filename,
                monitor=ckpt_cfg.monitor,
                mode=ckpt_cfg.mode,
                save_top_k=ckpt_cfg.save_top_k,
                save_last=ckpt_cfg.save_last,
                verbose=ckpt_cfg.verbose,
            )
        )

    if "early_stopping" in cfg.callbacks:
        es_cfg = cfg.callbacks.early_stopping
        callbacks.append(
            EarlyStopping(
                monitor=es_cfg.monitor,
                patience=es_cfg.patience,
                mode=es_cfg.mode,
                verbose=es_cfg.verbose,
            )
        )

    callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    return callbacks


def build_loggers(cfg: DictConfig):
    """Build Lightning loggers from the configuration"""
    loggers = []

    if "tensorboard" in cfg.logger:
        tb_cfg = cfg.logger.tensorboard
        loggers.append(
            TensorBoardLogger(
                save_dir=tb_cfg.save_dir,
                name=tb_cfg.name,
                version=tb_cfg.version,
                default_hp_metric=False,
            )
        )

    if "csv" in cfg.logger:
        csv_cfg = cfg.logger.csv
        loggers.append(
            CSVLogger(
                save_dir=csv_cfg.save_dir,
                name=csv_cfg.name,
            )
        )

    return loggers


def print_model_params(model: torch.nn.Module) -> None:
    """Print per-layer and total parameter"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 60)
    print("Model Parameter Summary")
    print("=" * 60)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0 and list(module.parameters()):
            n_params = sum(p.numel() for p in module.parameters())
            print(f"  {name:<45} {n_params:>12,}")
    print("-" * 60)
    print(f"  {'Total parameters:':<45} {total_params:>12,}")
    print(f"  {'Trainable parameters:':<45} {trainable_params:>12,}")
    print("=" * 60 + "\n")


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def train(cfg: DictConfig) -> dict:
    """
    Main training entry point managed by Hydra.

    Args:
        cfg: DictConfig object injected by Hydra.
    """
    if "seed" in cfg:
        L.seed_everything(cfg.seed, workers=True)

    print("=" * 60)
    print("GRN Planner Training (Hydra Powered)")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg))
    print("\n[train] Initializing WrappedAnnDataModule...")
    datamodule = WrappedAnnDataModule(
        config=cfg.data,
    )
    datamodule.setup(stage="fit")
    n_perts = datamodule.n_perts
    n_cell_types = datamodule.n_cell_types
    print(f"[train] Number of unique perturbations: {n_perts}; number of cell types: {n_cell_types}")

    # --- Initialize the model. ---
    print("\n[train] Initializing OrderPredModule...")
    train_ds = datamodule.train_dataset
    model = OrderPredModule(
        n_perts=n_perts,
        n_covs=n_cell_types,
        esm2_embeddings=train_ds.esm2_embeddings,
        edge_index=train_ds.edge_index,
        edge_attr=train_ds.edge_attr,
        cell_type_vocab=train_ds.cell_type_vocab,
        
        esm2_input_dim=cfg.model.esm2_input_dim,
        esm2_proj_dim=cfg.model.esm2_proj_dim,
        pert_emb_dim=cfg.model.pert_emb_dim,
        ct_emb_dim=cfg.model.ct_emb_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        use_weighted_loss=cfg.training.use_weighted_loss,
        next_step_weight=cfg.training.next_step_weight,
        scheduler_type=cfg.training.scheduler_type,
        warmup_epochs=cfg.training.warmup_epochs,
    )

    print_model_params(model)

    callbacks = build_callbacks(cfg)
    loggers = build_loggers(cfg)

    print("\n[train] Initializing Trainer...")
    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        strategy=cfg.trainer.strategy,
        precision=cfg.trainer.precision,
        max_epochs=cfg.trainer.max_epochs,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        val_check_interval=cfg.trainer.val_check_interval,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        callbacks=callbacks,
        logger=loggers,
    )

    # --- Train  ---
    print("\n[train] Starting training...")
    trainer.fit(model, datamodule=datamodule)

    # --- Test ---
    print("\n[train] Evaluating on the test set...")
    datamodule.setup(stage="test")
    
    # Load the best model automatically when ModelCheckpoint is enabled.
    ckpt_path = "best" if trainer.checkpoint_callback else None
    
    test_metrics = trainer.test(model, datamodule=datamodule, ckpt_path=ckpt_path)

    print("\n[train] Training completed")
    if trainer.checkpoint_callback:
        print(f"[train] Best checkpoint: {trainer.checkpoint_callback.best_model_path}")

    return test_metrics[0] if test_metrics else {}


if __name__ == "__main__":
    train()
