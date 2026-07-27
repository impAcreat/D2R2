import logging
from lightning.pytorch.callbacks import BaseFinetuning
import lightning as L

log = logging.getLogger(__name__)

class FreezeBackbone(BaseFinetuning):
        def __init__(self, backbone_freeze_epochs: int = 5, initial_lr_denominator: int = 2) -> None:
            super().__init__()
            self.backbone_freeze_epochs = backbone_freeze_epochs
            self.initial_lr_denominator = initial_lr_denominator

        def freeze_before_training(self, pl_module: L.LightningModule) -> None:
            if hasattr(pl_module, "get_backbone_modules"):
                backbone_modules = pl_module.get_backbone_modules()
            logging.info(f"Freezing backbone modules for {self.backbone_freeze_epochs} epochs.")
            self.freeze(backbone_modules)

        def finetune_function(self, pl_module: L.LightningModule, epoch: int, optimizer) -> None:
            if epoch == self.backbone_freeze_epochs:
                logging.info(f"Unfreezing backbone modules at epoch {epoch}.")
                if hasattr(pl_module, "get_backbone_modules"):
                    backbone_modules = pl_module.get_backbone_modules()
                self.unfreeze_and_add_param_group(backbone_modules, optimizer, initial_denom_lr=self.initial_lr_denominator)