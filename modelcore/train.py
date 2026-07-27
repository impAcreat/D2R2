import logging
from typing import List
import hydra
import lightning as L
import torch
from omegaconf import DictConfig
from lightning.pytorch.loggers import Logger
from d2r2.modelcore.utils import multi_instantiate
from d2r2.modelcore.models import PerturbationModel
from hydra.core.hydra_config import HydraConfig

log = logging.getLogger(__name__)


def load_model_weights(
    model: PerturbationModel,
    checkpoint_path: str,
    map_location: str | torch.device,
) -> PerturbationModel:
    """Load weights that belong to the current, cleaned model architecture.

    Paper checkpoints may contain parameters from earlier experimental
    modules. They are ignored, while every current MDDM parameter is required.
    RPM parameters may be loaded independently from their component
    checkpoints.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    saved_state = checkpoint.get("state_dict", checkpoint)
    current_state = model.state_dict()
    compatible_state = {
        key: value
        for key, value in saved_state.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    missing = sorted(set(current_state) - set(compatible_state))
    required_missing = [
        key
        for key in missing
        if not key.startswith(("rpm.", "_reference_rpm."))
    ]
    if required_missing:
        preview = ", ".join(required_missing[:8])
        raise RuntimeError(
            "Checkpoint is incompatible with the current MDDM architecture; "
            f"missing parameters include: {preview}"
        )

    model.load_state_dict(compatible_state, strict=False)
    ignored = len(saved_state) - len(compatible_state)
    log.info(
        "Loaded %d model tensors from %s (%d obsolete tensors ignored).",
        len(compatible_state),
        checkpoint_path,
        ignored,
    )
    return model


def train(runtime_context: dict):
    cfg = runtime_context["cfg"]

    # Set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info("Instantiating datamodule <%s>", cfg.data._target_)
    datamodule: L.LightningDataModule = hydra.utils.instantiate(
        cfg.data,
        seed=cfg.seed,
    )

    log.info("Instantiating model <%s>", cfg.model._target_)
    model: PerturbationModel = hydra.utils.instantiate(cfg.model, datamodule=datamodule)

    log.info("Instantiating callbacks...")
    callbacks: List[L.Callback] = multi_instantiate(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    loggers: List[Logger] = multi_instantiate(cfg.get("logger"))

    log.info("Instantiating trainer <%s>", cfg.trainer._target_)
    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.trainer, callbacks=callbacks, logger=loggers
    )
    
    if cfg.get("model_path"):
        map_location = cfg.get("map_location")
        legacy_map_location = cfg.get("map_loaction")
        if map_location is None and legacy_map_location is not None:
            map_location = legacy_map_location
            log.warning("Config key `map_loaction` is deprecated; use `map_location` instead.")
        if map_location is None:
            map_location = "cpu"

        log.info(
            "RANK %d loading model weights from %s",
            trainer.local_rank,
            cfg.model_path,
        )
        model = load_model_weights(model, cfg.model_path, map_location)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"), weights_only=False)

    train_metrics = trainer.callback_metrics

    summary_metrics_dict = {}
    if cfg.get("test"):
        log.info("Starting testing!")
        if cfg.get("train"):
            if (
                trainer.checkpoint_callback
                and trainer.checkpoint_callback.best_model_path != ""
            ):
                ckpt_path = trainer.checkpoint_callback.best_model_path
                log.info("Testing best checkpoint: %s", ckpt_path)
            else:
                ckpt_path = None
                log.warning(
                    "No best checkpoint found; testing current weights."
                )
        else:
            ckpt_path = cfg.get("ckpt_path")

        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
        summary_metrics_dict = model.summary_metrics.to_dict()[
            model.summary_metrics.columns[0]
        ]

    test_metrics = trainer.callback_metrics
    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics, **summary_metrics_dict}

    return metric_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    runtime_context = {"cfg": cfg, "trial_number": HydraConfig.get().job.get("num")}

    ## Train the model
    global metric_dict
    metric_dict = train(runtime_context)

    ## Combined metric
    metrics_use = cfg.get("metrics_to_optimize")
    if metrics_use:
        combined_metric = sum(
            [metric_dict.get(metric) * weight for metric, weight in metrics_use.items()]
        )
        return combined_metric


if __name__ == "__main__":
    main()
