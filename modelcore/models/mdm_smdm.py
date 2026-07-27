import math
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import lightning as L
from xformers.ops import SwiGLU

from d2r2.data.types import Batch
from d2r2.modelcore.models.base import PerturbationModel
from d2r2.modelcore.models.mdm_utils import (
    build_condition_vec,
    get_selected_gene_idxs,
    indices_to_values,
    logits_to_values,
    pos_perm_to_groups,
)
from d2r2.modelcore.models.mdm_sample import sample
from d2r2.modelcore.models.rpm import (
    AdaptiveOrderPolicy,
    RegulatoryPolicyModule,
    RPMMode,
)
from d2r2.modelcore.nn.mdm import Config
from d2r2.modelcore.nn.mdm import MDMSelfAttentionBlock
from d2r2.modelcore.nn.smdm import ControlEmbedder, PEOrdinalHead
from flash_attn.losses.cross_entropy import CrossEntropyLoss

from functools import partial
import logging

from d2r2.modelcore.models.rl_utils import SMDMRL

from d2r2.planner.src.models import order_pred_module

logger = logging.getLogger("MaskedDiffusionModel")


class MaskedDiffusionModel(PerturbationModel, SMDMRL):
    def __init__(
        self,
        n_genes: int,
        n_perts: int,
        base_config: str = "SMDM_Cell",
        num_effective_tokens: int = 1000,
        num_control_tokens: int = 4,
        num_perb_tokens: int = 2,
        num_bins: int = 1000,
        exact_expression_vocab: bool = False,
        num_all_genes: int | None = None,
        pretrain: bool = False,
        posttrain: bool = False,
        predict_on_validation: bool = False,
        use_discrete_control_expression: bool = False,
        inject_covariates: bool = False,
        lr: float | None = None,
        wd: float | None = None,
        beta1: float | None = 0.9,
        beta2: float | None = 0.95,
        lr_minimum: float | None = None,
        lr_monitor_key: str | None = None,
        warmup_steps_portion: float = 0.01,
        control_noise_std: float = 0.0,
        control_noise_anneal_portion: float = 0.5,
        control_noise_std_minimum: float = 0.0,
        dropout_conditioning: float = 0.1,
        dropout_attention: float = 0.0,
        dropout_path: float = 0.0,
        val_mc_steps: int = 8,
        mdm_zero_weight: float = 1.0,
        mdm_nonzero_weight: float = 4.0,
        datamodule: L.LightningDataModule | None = None,
        _debug_mode: bool = False,
        # Regulatory Policy Module (RPM)
        use_rpm: bool = False,
        rpm_mode: RPMMode | str = RPMMode.FULL,
        biological_prior_ckpt_path: Optional[str] = None,
        adaptive_policy_ckpt_path: Optional[str] = None,
        adaptive_weight: float = 0.1,
        rpm_rollout_temperature: float = 0.01,
        rpm_embedding_dim: int = 64,
        rpm_hidden_dim: int = 128,
        rpm_dropout: float = 0.0,
        # GRPO
        rl_stage: bool = False,
        grpo_group_size: int = 4,
        grpo_clip_epsilon: float = 0.15,
        grpo_kl_coefficient: float = 0.05,
        grpo_num_iterations: int = 1,
        grpo_steps_per_generation: int = 4,
        grpo_branch_step: int = 5,
        # Predict / generate
        predict_num_iters: int = 20,
        sample_temperature: float = 1.0,
        generation_order: str = "random",
        generation_order_path: Optional[str] = None,
        readout_mode: str = "lookup",
        test_generation_seed: Optional[int] = None,
        reveal_seq_output_dir: Optional[str] = None,
    ) -> None:
        super().__init__(
            datamodule=datamodule,
        )
        self.lr = lr or 4e-4
        self.wd = wd
        self.beta1 = beta1
        self.beta2 = beta2
        self.lr_minimum = lr_minimum or self.lr / 10
        self.warmup_steps_portion = warmup_steps_portion
        self.lr_monitor_key = "val_loss" if lr_monitor_key is None else lr_monitor_key
        self.control_noise_std = control_noise_std
        self.control_noise_anneal_portion = control_noise_anneal_portion
        self.control_noise_std_minimum = control_noise_std_minimum
        self.dropout_conditioning = dropout_conditioning
        self.dropout_attention = dropout_attention
        self.dropout_path = dropout_path
        self.val_mc_steps = val_mc_steps
        self.mdm_zero_weight = mdm_zero_weight
        self.mdm_nonzero_weight = mdm_nonzero_weight
        self.save_hyperparameters(ignore=["datamodule"])

        if n_genes is not None:
            self.n_genes = n_genes
        if n_perts is not None:
            self.n_perts = n_perts
        self.inject_covariates = inject_covariates
        self.n_total_covariates = 0
        if inject_covariates and datamodule is not None and datamodule.train_context is not None:
            self.n_total_covariates = sum(
                len(unique_covs)
                for unique_covs in datamodule.train_context.get("covariate_uniques", {}).values()
            )
        self.num_effective_tokens = num_effective_tokens
        self.num_control_tokens = num_control_tokens if not use_discrete_control_expression else num_effective_tokens
        self.num_perb_tokens = num_perb_tokens
        self.num_bins = num_bins
        self.exact_expression_vocab = exact_expression_vocab
        self.use_discrete_control_expression = use_discrete_control_expression
        self.num_all_genes = num_all_genes if num_all_genes is not None else self.n_genes
        self.pretrain = pretrain
        self.posttrain = posttrain
        self.strict_loading = not posttrain and not use_rpm
        self.predict_on_validation = predict_on_validation
        self._debug_mode = _debug_mode

        # Predict
        self.predict_num_iters = predict_num_iters
        self.sample_temperature = sample_temperature
        self.generation_order = generation_order
        self.generation_order_path = generation_order_path
        self.readout_mode = readout_mode.lower()
        if self.readout_mode not in {"lookup", "expectation"}:
            raise ValueError(
                "readout_mode must be either 'lookup' or 'expectation'."
            )
        static_generation_order = torch.empty(0, dtype=torch.long)
        if self.generation_order == "static":
            if self.generation_order_path is None:
                raise ValueError(
                    "generation_order_path is required when generation_order='static'."
                )
            static_generation_order = torch.load(
                self.generation_order_path,
                map_location="cpu",
                weights_only=True,
            ).long()
            if static_generation_order.ndim != 1:
                raise ValueError(
                    "Static generation order must be a one-dimensional index tensor."
                )
        self.register_buffer(
            "_static_generation_order",
            static_generation_order,
            persistent=False,
        )
        self.test_generation_seed = test_generation_seed
        self.reveal_seq_output_dir = reveal_seq_output_dir
        self._reveal_seq_batch_idx = 0

        # RPM and GRPO
        self.use_rpm = use_rpm
        self.rpm_mode = RPMMode(rpm_mode)
        self.biological_prior_ckpt_path = biological_prior_ckpt_path
        self.adaptive_policy_ckpt_path = adaptive_policy_ckpt_path
        self.adaptive_weight = adaptive_weight
        self.rpm_rollout_temperature = rpm_rollout_temperature
        self.rl_stage = rl_stage
        self.grpo_group_size = grpo_group_size
        self.grpo_clip_epsilon = grpo_clip_epsilon
        self.grpo_kl_coefficient = grpo_kl_coefficient
        self.grpo_num_iterations = grpo_num_iterations
        self.grpo_steps_per_generation = grpo_steps_per_generation
        self.grpo_branch_step = grpo_branch_step
        if (
            self.rl_stage
            and not 1 <= self.grpo_branch_step < self.predict_num_iters
        ):
            raise ValueError(
                "grpo_branch_step uses 1-based indexing and must be between "
                "1 and predict_num_iters - 1. The final reveal cannot branch "
                "because no alternative suffix remains."
            )
        self.rpm: Optional[RegulatoryPolicyModule] = None
        self._reference_rpm: Optional[RegulatoryPolicyModule] = None
        if rl_stage:
            self.automatic_optimization = False

        assert not (use_discrete_control_expression and num_control_tokens > 0), \
            "Using discrete control expression is mutually exclusive with setting number of control tokens"
        
        # answer_tokens = self.n_genes
        answer_tokens = num_effective_tokens
        num_control_tokens = self.num_control_tokens
        context_len = answer_tokens + 1 + num_control_tokens + num_perb_tokens # 1 for BOS token
                
        logger.info(f"n_genes: {self.n_genes}, n_perts: {self.n_perts}, context_len: {context_len}")
        
        # control_condition_dim = self.n_genes
        perb_condition_dim = self.n_perts
        if self.inject_covariates:
            perb_condition_dim += self.n_total_covariates
        
        self.config: Config = Config.from_name(base_config, block_size=context_len, vocab_size=num_bins + 2) # +2 for PAD and MASK tokens
        logger.info(f"Using base config: {base_config} with block_size={context_len}, vocab_size={num_bins + 2}")
        self._build_model(perb_condition_dim)
        self.loss_fn = CrossEntropyLoss(reduction="none")
        self.selected_gene_idxs: Optional[torch.Tensor] = None
        
        self.apply(partial(self._init_weights, n_layer=self.config.n_layer))
        if self.use_rpm:
            self.rpm = self._build_rpm(
                embedding_dim=rpm_embedding_dim,
                hidden_dim=rpm_hidden_dim,
                dropout=rpm_dropout,
            )
            if self.rl_stage:
                import copy

                self._reference_rpm = copy.deepcopy(self.rpm)
                self._reference_rpm.set_trainable_components(
                    biological_prior=False,
                    adaptive_policy=False,
                )
                self._reference_rpm.eval()
        if self.rl_stage:
            self._freeze_mddm(True)
            self._set_rpm_stage(adaptive_trainable=True)
        elif self.use_rpm:
            self._set_rpm_stage(adaptive_trainable=False)

    def _build_rpm(
        self,
        *,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> RegulatoryPolicyModule:
        biological_prior = None
        if self.rpm_mode in {RPMMode.PRIOR, RPMMode.FULL}:
            if self.biological_prior_ckpt_path is None:
                raise ValueError(
                    f"RPM mode {self.rpm_mode.value!r} requires "
                    "biological_prior_ckpt_path."
                )
            biological_prior = (
                order_pred_module.OrderPredModule.load_from_checkpoint(
                    self.biological_prior_ckpt_path,
                    map_location="cpu",
                )
            )

        adaptive_policy = None
        if self.rpm_mode in {RPMMode.LEARNED, RPMMode.FULL}:
            adaptive_policy = AdaptiveOrderPolicy(
                n_genes=self.num_effective_tokens,
                n_perts=self.n_perts,
                n_covs=self._infer_prior_n_covariates(
                    self.biological_prior_ckpt_path
                ),
                token_vocab_size=self.config.padded_vocab_size,
                emb_dim=embedding_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )

        rpm = RegulatoryPolicyModule(
            mode=self.rpm_mode,
            biological_prior=biological_prior,
            adaptive_policy=adaptive_policy,
            adaptive_weight=self.adaptive_weight,
        )
        if self.adaptive_policy_ckpt_path is not None:
            rpm.load_adaptive_checkpoint(self.adaptive_policy_ckpt_path)
        return rpm
        
    def _init_weights(self, module: nn.Module, n_layer) -> None:    
        # GPT-NeoX  https://arxiv.org/pdf/2204.06745.pdf
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / 5 / self.config.n_embd))
            # RWKV: set it to 1e-4
            # torch.nn.init.uniform_(module.weight,  -1e-4, 1e-4)
        elif isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / 5 / self.config.n_embd))
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        # GPT-NeoX
        for name, p in module.named_parameters():
            if (name == "w3.weight" and isinstance(module, SwiGLU) or (name=="proj.weight" and isinstance(module, MDMSelfAttentionBlock))):  #if use xformer swiglu, fc2 layer will be renamed to w3
                nn.init.normal_(p, mean=0.0, std=1 / math.sqrt(self.config.n_embd)  /  n_layer)
            if (name == "queries" and (isinstance(module, ControlEmbedder))):
                nn.init.normal_(p, mean=0.0, std=0.01)

    def _build_model(self, perb_condition_dim) -> None:
        config = self.config

        if self.pretrain:
            self.cond_pos_embed = None
            self.perb_proj = self.control_proj = None
        else:
            self.cond_pos_embed = nn.Embedding(self.num_control_tokens + self.num_perb_tokens, config.n_embd)
            self.perb_proj = nn.Embedding(perb_condition_dim, self.num_perb_tokens * config.n_embd)
            if not self.use_discrete_control_expression:
                self.control_proj = ControlEmbedder(
                    input_dim=self.n_genes,
                    token_dim=config.n_embd,
                    seq_len=self.num_control_tokens,
                    config=config
                )
        output_bins = self.num_bins if self.exact_expression_vocab else self.config.padded_vocab_size - 2
        self.lm_head = PEOrdinalHead(num_bins=output_bins, config=config)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.padded_vocab_size, config.n_embd), # the last token for MASK
                wge=nn.Embedding(self.num_all_genes, config.n_embd), # gene embedding as learnable position embedding
                h=nn.ModuleList(MDMSelfAttentionBlock(config, attn_drop_rate=self.dropout_attention, path_drop_rate=self.dropout_path) for _ in range(config.n_layer)),
                ln_f=config.norm_class(config.n_embd, eps=config.norm_eps),
            )
        )
        self.pad_token_id = config.padded_vocab_size - 2
        self.mask_token_id = config.padded_vocab_size - 1
        logger.info(f"Mask_token_id={self.mask_token_id}")

    def get_backbone_modules(self) -> List[nn.Module]:
        return [self.transformer]
        
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()), lr=self.lr, betas=[self.beta1, self.beta2], weight_decay=self.wd)
        self.total_steps = self.trainer.estimated_stepping_batches
        
        # step-level warmup into cosine annealing to self.lr_minimum
        self.warmup_steps = self.warmup_steps_portion * self.total_steps
        def _lr_lambda(step: int):
            if step < self.warmup_steps and self.warmup_steps > 0:
                return float(step) / float(max(1, self.warmup_steps))
            # progress in [0,1]
            progress = (step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            progress = min(1.0, max(0.0, progress))
            # cosine from 1.0 -> min_ratio
            min_ratio = float(self.lr_minimum) / float(self.lr) if (self.lr and self.lr_minimum is not None) else 0.0
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        lr_scheduler = {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
            "monitor": self.lr_monitor_key,
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}
        
    def add_random_mask(self, batch, mask_id=None, eps=1e-3):
        if mask_id is None:
            mask_id = self.mask_token_id
        b, l = batch.shape
        t = torch.rand((b,), device=batch.device)

        p_mask = (1 - eps) * t + eps
        p_mask = p_mask[:, None].repeat(1, l)

        mask_indices = torch.rand((b, l), device=batch.device) < p_mask
        noisy_batch = torch.where(mask_indices, mask_id, batch)
        return noisy_batch, mask_indices, p_mask
    
    def get_control_noise_std(self) -> float:
        if self.transformer.training:
            step = self.trainer.global_step
            progress = (step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            progress = min(1.0, max(0.0, progress))
            ratio = min(1.0, max(0.0, (1.0 - progress / self.control_noise_anneal_portion)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * ratio))
            return self.control_noise_std_minimum + (self.control_noise_std - self.control_noise_std_minimum) * cosine
        else:
            return 0.0
    
    def encode_conds(self, control_conds: Optional[torch.Tensor], perb_conds: Optional[torch.Tensor], batch_size, dtype, device) -> torch.Tensor:
        if control_conds is not None:
            if self.use_discrete_control_expression:
                control_emb = self.transformer.wte(control_conds)
            else:
                noise_std = self.get_control_noise_std()
                control_emb = self.control_proj(control_conds, noise_std).view(
                    -1, self.num_control_tokens, self.config.n_embd
                )
        else:
            control_emb = torch.zeros((batch_size, self.num_control_tokens, self.config.n_embd), dtype=dtype, device=device)
        if perb_conds is not None:
            # perb_id = perb_conds.argmax(dim=1)
            perb_emb = perb_conds @ self.perb_proj.weight
            perb_emb = perb_emb.view(batch_size, self.num_perb_tokens, self.config.n_embd)
            # perb_emb = self.perb_proj(perb_id).view(B, self.num_perb_tokens, self.config.n_embd)
        else:
            perb_emb = torch.zeros((batch_size, self.num_perb_tokens, self.config.n_embd), dtype=dtype, device=device)
        cond_emb = torch.cat([control_emb, perb_emb], dim=1)
        return cond_emb
    
    def forward(
        self, gene_ids: torch.Tensor, expression_tokens: torch.Tensor, control_conds: Optional[torch.Tensor] = None, perb_conds: Optional[torch.Tensor] = None,
        condition_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = expression_tokens.size()
        prepend_offset = self.num_control_tokens + self.num_perb_tokens if not self.pretrain else 0

        block_size = self.config.block_size
        input_sequence_length = T + prepend_offset
        assert block_size >= input_sequence_length, f"Cannot forward sequence of length {input_sequence_length}, block size is only {block_size}"
        
        # passing `attn_mask` to SDPA downgrades it to use the inefficient implementation. since we only need the mask
        # for the kv-cache support (only during inference), we only create it in that situation
        # this will be resolved by https://github.com/pytorch/pytorch/issues/96099

        # forward the model itself
        x = self.transformer.wte(expression_tokens)  # token embeddings of shape (b, t, n_embd)
        gene_emb = self.transformer.wge(gene_ids)  # (b, t, n_embd)
        x = x + gene_emb
        if not self.pretrain:
            # prepare condition embeddings
            if condition_emb is not None:
                cond_emb = condition_emb
            else:
                cond_emb = self.encode_conds(control_conds, perb_conds, B, x.dtype, x.device)  # (b, cond_len, n_embd)
            if self.transformer.training and self.dropout_conditioning > 0.0:
                # randomly drop condition embeddings
                drop_mask = (torch.rand(B, 1, 1, device=cond_emb.device) > self.dropout_conditioning).float()
                cond_emb = cond_emb * drop_mask
            cond_pos_embed = self.cond_pos_embed(torch.arange(cond_emb.shape[1], device=expression_tokens.device).unsqueeze(0).expand(B, -1))
            cond_emb = cond_emb + cond_pos_embed
        else:
            cond_emb = torch.zeros((B, 0, self.config.n_embd), dtype=x.dtype, device=x.device)
        
        x = torch.cat([cond_emb, x], dim=1)  # (b, cond_len + t, n_embd)
        # sanity check
        assert x.shape[1] == input_sequence_length, f"Sequence length {x.shape[1]} not equal to expected {input_sequence_length}"

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        full_logits = self.lm_head(x)  # (b, seq_len, vocab_size)
        return full_logits[:, -T:, :]  # return only the logits for the original tokens
    
    def on_train_epoch_start(self) -> None:
        """Select the trainable components for MDDM or RPM training."""
        if self.rl_stage:
            self._freeze_mddm(True)
            self._set_mddm_mode(False)
            self._set_rpm_stage(adaptive_trainable=True)
            return

        self._freeze_mddm(False)
        self._set_mddm_mode(True)
        self._set_rpm_stage(adaptive_trainable=False)

    def unpack_batch(self, batch: Batch):
        observed_perturbed_expression = batch.gene_expression.squeeze()
        control_expression = (
            batch.controls.squeeze() if batch.controls is not None else None
        )
        perturbation = None if self.pretrain else batch.perturbations.squeeze()
        covariates = batch.covariates if batch.covariates is not None else None
        embeddings = (
            batch.embeddings.squeeze() if batch.embeddings is not None else None
        )
        gene_expression_original = batch.gene_expression_original.squeeze() if batch.gene_expression_original is not None else None
        bin_edges = batch.bin_edges.squeeze() if batch.bin_edges is not None else None
        gene_ids = torch.asarray(batch.gene_ids)
        gene_ids_original = torch.asarray(batch.gene_ids_original) if batch.gene_ids_original is not None else None
        if gene_ids.size(-1) == 1:
            gene_ids = gene_ids.squeeze(-1).unsqueeze(0).expand(observed_perturbed_expression.shape[0], -1)
        if gene_ids.size(0) == 1:
            gene_ids = gene_ids.expand(observed_perturbed_expression.shape[0], -1)
        if gene_ids_original is not None:
            if gene_ids_original.size(-1) == 1:
                gene_ids_original = gene_ids_original.squeeze(-1).unsqueeze(0).expand(observed_perturbed_expression.shape[0], -1)
            if gene_ids_original.size(0) == 1:
                gene_ids_original = gene_ids_original.expand(observed_perturbed_expression.shape[0], -1)
            if self.selected_gene_idxs is None:
                self.selected_gene_idxs = get_selected_gene_idxs(gene_ids, gene_ids_original).cpu()
        if bin_edges is not None:
            bin_edges = bin_edges.unsqueeze(0).expand(observed_perturbed_expression.shape[0], -1)

        return (
            observed_perturbed_expression,
            control_expression,
            perturbation,
            covariates,
            embeddings,
            gene_expression_original,
            bin_edges,
            gene_ids,
            gene_ids_original,
        )
    
    def _mdm_step(
        self,
        gene_ids: torch.Tensor,
        target_tokens: torch.Tensor,
        noisy_tokens: torch.Tensor,
        mask_indices: torch.Tensor,
        control_expression: Optional[torch.Tensor],
        condition_vec: Optional[torch.Tensor],
        p_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        logits = self(gene_ids, noisy_tokens, control_expression, condition_vec)

        masked_logits = logits[mask_indices]
        masked_target_tokens = target_tokens[mask_indices]

        per_token_loss = self.loss_fn(masked_logits, masked_target_tokens)
        preds = masked_logits.argmax(dim=-1)
        nonzero_mask = masked_target_tokens != 0
        pred_nonzero = preds != 0

        token_weights = torch.full_like(per_token_loss, self.mdm_zero_weight)
        if self.mdm_nonzero_weight != self.mdm_zero_weight:
            token_weights = torch.where(
                nonzero_mask,
                torch.full_like(token_weights, self.mdm_nonzero_weight),
                token_weights,
            )

        eval_loss_num = per_token_loss.sum()
        eval_loss_den = torch.tensor(masked_target_tokens.numel(), device=logits.device, dtype=per_token_loss.dtype)
        if p_mask is not None:
            eval_loss_num = (per_token_loss / p_mask[mask_indices]).sum()
            eval_loss_den = torch.tensor(target_tokens.numel(), device=logits.device, dtype=per_token_loss.dtype)
            token_weights = token_weights / p_mask[mask_indices]

        weighted_loss_num = (per_token_loss * token_weights).sum()
        weighted_loss_den = token_weights.sum()
        count = torch.tensor(masked_target_tokens.numel(), device=logits.device, dtype=torch.long)
        nonzero_count = nonzero_mask.sum()
        correct = (preds == masked_target_tokens).sum()
        nonzero_correct = ((preds == masked_target_tokens) & nonzero_mask).sum()
        nonzero_loss_sum = per_token_loss[nonzero_mask].sum()

        return {
            "logits": logits,
            "loss": weighted_loss_num / weighted_loss_den.clamp(min=1.0),
            "ce": per_token_loss.mean(),
            "eval_loss_num": eval_loss_num,
            "eval_loss_den": eval_loss_den,
            "count": count,
            "nonzero_count": nonzero_count,
            "acc": correct.float() / count.clamp(min=1),
            "nonzero_acc": nonzero_correct.float() / nonzero_count.clamp(min=1),
            "nonzero_ce": nonzero_loss_sum / nonzero_count.clamp(min=1),
            "pred_nonzero_rate": pred_nonzero.float().mean(),
        }

    def training_step(self, batch: Batch, batch_idx: int):
        return (
            self._training_step_rl(batch)
            if self.rl_stage
            else self._training_step_mddm(batch)
        )

    def _training_step_mddm(self, batch: Batch) -> torch.Tensor:
        (
            observed_perturbed_expression,
            control_expression,
            perturbation,
            covariates,
            _embeddings,
            _gene_expression_original,
            _bin_edges,
            gene_ids,
            _gene_ids_original,
        ) = self.unpack_batch(batch)

        target_tokens = observed_perturbed_expression
        batch_size = target_tokens.shape[0]
        condition_vec = build_condition_vec(
            perturbation,
            covariates,
            inject_covariates=self.inject_covariates,
            n_perts=self.n_perts,
            n_total_covariates=self.n_total_covariates,
            device=target_tokens.device,
        )
        noisy_tokens, mask_indices, p_mask = self.add_random_mask(target_tokens)
        mdm_output = self._mdm_step(
            gene_ids,
            target_tokens,
            noisy_tokens,
            mask_indices,
            control_expression,
            condition_vec,
            p_mask=p_mask,
        )
        loss = mdm_output["loss"]

        self.log("train/mdm_loss", loss, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("train/mdm_ce", mdm_output["ce"].detach(), prog_bar=False, sync_dist=True, batch_size=batch_size)
        self.log("train/acc", mdm_output["acc"].detach(), prog_bar=False, sync_dist=True, batch_size=batch_size)
        self.log("train/nonzero_ce", mdm_output["nonzero_ce"].detach(), prog_bar=False, sync_dist=True, batch_size=batch_size)
        self.log("train/nonzero_acc", mdm_output["nonzero_acc"].detach(), prog_bar=False, sync_dist=True, batch_size=batch_size)
        self.log("train/pred_nonzero_rate", mdm_output["pred_nonzero_rate"].detach(), prog_bar=False, sync_dist=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        (
            target_tokens,
            control_expression,
            perturbation,
            covariates,
            _embeddings,
            original_expression,
            bin_edges,
            gene_ids,
            _gene_ids_original,
        ) = self.unpack_batch(batch)

        condition = build_condition_vec(
            perturbation,
            covariates,
            inject_covariates=self.inject_covariates,
            n_perts=self.n_perts,
            n_total_covariates=self.n_total_covariates,
            device=target_tokens.device,
        )
        noisy_tokens, mask, mask_probability = self.add_random_mask(target_tokens)
        output = self._mdm_step(
            gene_ids,
            target_tokens,
            noisy_tokens,
            mask,
            control_expression,
            condition,
            p_mask=mask_probability,
        )
        metrics = {
            "val/mdm_loss": output["loss"],
            "val/mdm_ce": output["ce"],
            "val/acc": output["acc"],
            "val/nonzero_acc": output["nonzero_acc"],
        }

        if (
            control_expression is not None
            and original_expression is not None
            and bin_edges is not None
        ):
            with torch.no_grad():
                generated_tokens = self.generate(
                    control_expression,
                    perturbation,
                    gene_ids,
                    covariates=covariates,
                    temperature=self.sample_temperature,
                )
                generated_values = indices_to_values(
                    generated_tokens.long(), bin_edges
                )
                metrics["val/final_delta_corr"] = self._delta_pearson_reward(
                    generated_values,
                    original_expression.float(),
                    control_expression,
                ).mean()

        self.log_dict(
            metrics,
            prog_bar=True,
            sync_dist=True,
            batch_size=target_tokens.shape[0],
        )
        return output["loss"]

    def generate(self, 
        control_expression: torch.Tensor,
        perturbation: Optional[torch.Tensor],
        gene_ids: torch.Tensor,
        covariates: Optional[dict] = None,
        bin_edges: Optional[torch.Tensor] = None,
        return_expected_values: bool = False,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Generate MDDM tokens or per-step posterior expectations."""
        if return_expected_values and bin_edges is None:
            raise ValueError("bin_edges are required for expectation readout.")
        B = control_expression.shape[0]
        seqlen = self.num_effective_tokens
        device = control_expression.device
        dtype = control_expression.dtype
        gene_ids = gene_ids.to(device)
        
        # Prepare condition embeddings
        condition_vec = build_condition_vec(
            perturbation,
            covariates,
            inject_covariates=self.inject_covariates,
            n_perts=self.n_perts,
            n_total_covariates=self.n_total_covariates,
            device=device,
        )
        condition_emb = self.encode_conds(control_expression, condition_vec, B, dtype, device)  # (b, cond_len, n_embd)
        
        # Initialize input with MASK tokens
        input_tokens = torch.full((B, seqlen), self.mask_token_id, dtype=torch.long, device=device)  # MASK token id
        expected_values = (
            torch.zeros((B, seqlen), dtype=torch.float, device=device)
            if return_expected_values
            else None
        )

        if not self.use_rpm:
            dynamic_score_order = self.generation_order in {
                "confidence_high",
                "confidence_low",
                "entropy_low",
                "entropy_high",
            }
            if self.generation_order == "random":
                pos_perm = torch.stack(
                    [torch.randperm(seqlen, device=device) for _ in range(B)], dim=0
                )
            elif self.generation_order == "static":
                if self._static_generation_order.numel() != seqlen:
                    raise ValueError(
                        "Static generation order length "
                        f"{self._static_generation_order.numel()} does not match "
                        f"the effective sequence length {seqlen}."
                    )
                order = self._static_generation_order.to(device)
                if not torch.equal(
                    torch.sort(order).values,
                    torch.arange(seqlen, device=device),
                ):
                    raise ValueError(
                        "Static generation order must be a permutation of all gene indices."
                    )
                pos_perm = order.unsqueeze(0).expand(B, -1)
            elif dynamic_score_order:
                pos_perm = None
            else:
                raise ValueError(
                    f"Unsupported generation_order={self.generation_order!r}; "
                    "expected random, static, confidence_high, confidence_low, "
                    "entropy_low, or entropy_high."
                )
            unmask_groups = (
                None
                if pos_perm is None
                else pos_perm_to_groups(pos_perm, num_iters=self.predict_num_iters)
            )
            base_group_size = seqlen // self.predict_num_iters

            for unmask_iter in range(self.predict_num_iters):
                logits = self(
                    gene_ids=gene_ids,
                    expression_tokens=input_tokens,
                    condition_emb=condition_emb,
                )  # (B, T, V)
                
                sampled_tokens = sample(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                ).squeeze(-1)

                if dynamic_score_order:
                    probs = torch.softmax(logits.float(), dim=-1)
                    if self.generation_order.startswith("confidence_"):
                        order_score = probs.amax(dim=-1)
                        select_largest = self.generation_order == "confidence_high"
                    else:
                        order_score = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                        select_largest = self.generation_order == "entropy_high"

                    still_masked = input_tokens == self.mask_token_id
                    fill_value = -float("inf") if select_largest else float("inf")
                    order_score = order_score.masked_fill(~still_masked, fill_value)
                    if unmask_iter < self.predict_num_iters - 1:
                        unmask_size = base_group_size
                    else:
                        unmask_size = seqlen - base_group_size * (self.predict_num_iters - 1)
                    _, next_indices = torch.topk(
                        order_score,
                        k=unmask_size,
                        dim=-1,
                        largest=select_largest,
                    )
                    unmask = torch.zeros(
                        (B, seqlen), dtype=torch.bool, device=device
                    )
                    unmask.scatter_(1, next_indices, True)
                    unmask = unmask & still_masked
                else:
                    unmask = unmask_groups == unmask_iter
                if expected_values is not None:
                    step_expectation = logits_to_values(logits, bin_edges)
                    expected_values = torch.where(
                        unmask, step_expectation, expected_values
                    )
                input_tokens = torch.where(unmask, sampled_tokens, input_tokens)
            return expected_values if expected_values is not None else input_tokens

        else:
            covs = None
            if isinstance(covariates, dict):
                cov_list = [v.to(device) for v in covariates.values()]
                if cov_list:
                    covs = torch.cat(cov_list, dim=1)

            revealed = torch.zeros((B, seqlen), dtype=torch.bool, device=device)
            base_group_size = seqlen // self.predict_num_iters
            reveal_seq = [] if self.reveal_seq_output_dir is not None else None

            for unmask_iter in range(self.predict_num_iters):
                logits = self(
                    gene_ids=gene_ids,
                    expression_tokens=input_tokens,
                    condition_emb=condition_emb,
                )  # (B, T, V)

                sampled_tokens = sample(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                ).squeeze(-1)

                rpm_scores = self.rpm(input_tokens, perturbation, covs)
                rpm_scores = rpm_scores.masked_fill(revealed, -float("inf"))
                if unmask_iter < self.predict_num_iters - 1:
                    unmask_size = base_group_size
                else:
                    unmask_size = seqlen - base_group_size * (self.predict_num_iters - 1)

                # Deterministic top-k is invariant to positive softmax temperature.
                # Selecting logits directly avoids tail underflow tying unrevealed
                # positions with already masked positions at probability zero.
                _, next_indices = torch.topk(rpm_scores, k=unmask_size, dim=-1)
                unmask = torch.zeros((B, seqlen), dtype=torch.bool, device=device)
                unmask.scatter_(1, next_indices, True)
                unmask = unmask & ~revealed

                if expected_values is not None:
                    step_expectation = logits_to_values(logits, bin_edges)
                    expected_values = torch.where(
                        unmask, step_expectation, expected_values
                    )
                input_tokens = torch.where(unmask, sampled_tokens, input_tokens)
                revealed = revealed | unmask
                if reveal_seq is not None:
                    reveal_seq.append(next_indices.detach().cpu())

            if not bool(revealed.all()):
                missing = int((~revealed).sum().item())
                raise RuntimeError(f"Planner inference left {missing} tokens masked.")
            if reveal_seq is not None:
                output_dir = Path(self.reveal_seq_output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                rank = (
                    torch.distributed.get_rank()
                    if torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                    else 0
                )
                output_path = output_dir / (
                    f"rank{rank:02d}_batch{self._reveal_seq_batch_idx:06d}.pt"
                )
                temp_path = output_path.with_suffix(".pt.tmp")
                saved_covariates = None
                if isinstance(covariates, dict):
                    saved_covariates = {
                        key: value.detach().cpu() for key, value in covariates.items()
                    }
                torch.save(
                    {
                        "pert": perturbation.detach().cpu(),
                        "cov": saved_covariates,
                        "reveal_seq": reveal_seq,
                    },
                    temp_path,
                )
                os.replace(temp_path, output_path)
                self._reveal_seq_batch_idx += 1
            return expected_values if expected_values is not None else input_tokens

    def on_test_start(self) -> None:
        super().on_test_start()
        self._reveal_seq_batch_idx = 0
        if self.test_generation_seed is not None:
            torch.manual_seed(int(self.test_generation_seed))

    def predict(self, batch: Batch) -> torch.Tensor:
        """Generate continuous expression directly from MDDM."""
        (
            control_expression,
            _,
            perturbation,
            covariates,
            _embeddings,
            _gene_expression_original,
            bin_edges,
            gene_ids,
            gene_ids_original,
        ) = self.unpack_batch(batch)
        control_expression = control_expression.to(self.device)
        perturbation = perturbation.to(self.device) if perturbation is not None else None
        gene_ids = gene_ids.to(self.device)
        gene_ids_original = gene_ids_original.to(self.device) if gene_ids_original is not None else None
        bin_edges = bin_edges.to(self.device) if bin_edges is not None else None

        with torch.no_grad():
            BATCH_SIZE = 128
            generated_outputs = []
            for i in range(0, control_expression.shape[0], BATCH_SIZE):
                batch_control_expression = control_expression[i : i + BATCH_SIZE]
                batch_perturbation = perturbation[i : i + BATCH_SIZE]
                batch_gene_ids = gene_ids[i : i + BATCH_SIZE]
                batch_bin_edges = bin_edges[i : i + BATCH_SIZE]
                batch_covariates = None
                if covariates is not None:
                    batch_covariates = {
                        k: v[i : i + BATCH_SIZE].to(self.device)
                        for k, v in covariates.items()
                    }

                batch_output = self.generate(
                    batch_control_expression,
                    batch_perturbation,
                    batch_gene_ids,
                    covariates=batch_covariates,
                    bin_edges=batch_bin_edges,
                    return_expected_values=self.readout_mode == "expectation",
                    temperature=self.sample_temperature,
                )
                generated_outputs.append(batch_output)

            generated = torch.cat(generated_outputs, dim=0)

        if self.readout_mode == "expectation":
            return generated.float()
        return indices_to_values(generated.long(), bin_edges)

    def _freeze_mddm(self, freeze: bool) -> None:
        flag = not freeze
        self.transformer.requires_grad_(flag)
        self.lm_head.requires_grad_(flag)

        if not self.pretrain:
            self.cond_pos_embed.requires_grad_(flag)
            self.perb_proj.requires_grad_(flag)
            if self.control_proj is not None:
                self.control_proj.requires_grad_(flag)

    def _set_mddm_mode(self, training: bool) -> None:
        self.transformer.train(training)
        self.lm_head.train(training)

        if not self.pretrain:
            self.cond_pos_embed.train(training)
            self.perb_proj.train(training)
            if self.control_proj is not None:
                self.control_proj.train(training)

    def _set_rpm_stage(self, adaptive_trainable: bool) -> None:
        if self.rpm is None:
            return
        self.rpm.set_trainable_components(
            biological_prior=False,
            adaptive_policy=adaptive_trainable,
        )
        # The policy contains dropout only as a configurable architectural
        # option; paper experiments use zero dropout and deterministic mode.
        self.rpm.train(adaptive_trainable)
        if self.rpm.biological_prior is not None:
            self.rpm.biological_prior.eval()
        if self._reference_rpm is not None:
            self._reference_rpm.eval()

    @staticmethod
    def _infer_prior_n_covariates(checkpoint_path: Optional[str]) -> int:
        if checkpoint_path is None:
            return 1
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            return int(
                checkpoint.get("hyper_parameters", {}).get("n_covs", 1)
            )
        except Exception as exc:
            logger.warning(
                "Could not infer prior covariate count from %s: %s",
                checkpoint_path,
                exc,
            )
            return 1
