"""GRPO training for the adaptive component of RPM.

The paper uses one causal intervention at a configurable reveal step.  The
trajectory prefix is shared, K alternative gene subsets are sampled at the
branch step, and every suffix is completed with a frozen reference policy.
The sampled subset is optimized using terminal Delta Pearson reward.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from d2r2.data.types import Batch
from d2r2.modelcore.models.mdm_sample import sample
from d2r2.modelcore.models.mdm_utils import build_condition_vec, indices_to_values


def ordered_subset_log_probability(
    probabilities: torch.Tensor,
    selected_indices: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Log probability of an ordered sample drawn without replacement."""
    selected = torch.gather(probabilities, -1, selected_indices).clamp_min(eps)
    removed_mass = torch.cumsum(selected, dim=-1) - selected
    return (selected.log() - (1.0 - removed_mass).clamp_min(eps).log()).sum(-1)


def normalize_group_rewards(
    rewards: torch.Tensor,
    batch_size: int,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize the K rewards belonging to each input cell."""
    grouped = rewards.reshape(batch_size, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
    return ((grouped - mean) / std).reshape(batch_size * group_size)


def reveal_size_at_step(
    sequence_length: int,
    num_steps: int,
    step_index: int,
) -> int:
    """Return the number of genes revealed at a zero-based diffusion step."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive.")
    if num_steps < 1 or num_steps > sequence_length:
        raise ValueError(
            "num_steps must be between 1 and sequence_length, inclusive."
        )
    if step_index < 0 or step_index >= num_steps:
        raise ValueError("step_index must be in [0, num_steps).")

    base_size = sequence_length // num_steps
    if step_index < num_steps - 1:
        return base_size
    return sequence_length - base_size * (num_steps - 1)


def clipped_grpo_loss(
    current_log_probability: torch.Tensor,
    old_log_probability: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    """PPO-style clipped surrogate used by GRPO."""
    ratio = (current_log_probability - old_log_probability.detach()).exp()
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    advantage = advantage.detach()
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


def categorical_kl(
    current_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    unavailable: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """KL between current and reference distributions over available genes."""
    temperature = max(float(temperature), 1e-6)
    current = (current_logits.float() / temperature).masked_fill(unavailable, -1e9)
    reference = (reference_logits.float() / temperature).masked_fill(
        unavailable, -1e9
    )
    current_log_probability = F.log_softmax(current, dim=-1)
    reference_log_probability = F.log_softmax(reference, dim=-1)
    return (
        current_log_probability.exp()
        * (current_log_probability - reference_log_probability)
    ).sum(dim=-1)


def branch_diagnostics(
    selected_indices: torch.Tensor,
    final_tokens: torch.Tensor,
    rewards: torch.Tensor,
    batch_size: int,
    group_size: int,
    sequence_length: int,
) -> dict[str, torch.Tensor]:
    """Measure action and outcome diversity across the K branches."""
    selected_mask = torch.zeros(
        batch_size * group_size,
        sequence_length,
        dtype=torch.bool,
        device=selected_indices.device,
    )
    selected_mask.scatter_(1, selected_indices, True)
    selected_mask = selected_mask.reshape(batch_size, group_size, sequence_length)
    final_tokens = final_tokens.reshape(batch_size, group_size, sequence_length)
    rewards = rewards.reshape(batch_size, group_size)

    overlaps: list[torch.Tensor] = []
    hamming_distances: list[torch.Tensor] = []
    subset_size = selected_indices.shape[1]
    for first in range(group_size):
        for second in range(first + 1, group_size):
            intersection = (
                selected_mask[:, first] & selected_mask[:, second]
            ).sum(dim=-1)
            overlaps.append(intersection.float() / max(subset_size, 1))
            hamming_distances.append(
                (final_tokens[:, first] != final_tokens[:, second])
                .float()
                .mean(dim=-1)
            )

    zero = rewards.new_zeros(1)
    overlap = torch.cat(overlaps) if overlaps else zero
    hamming = torch.cat(hamming_distances) if hamming_distances else zero
    return {
        "action_overlap": overlap.mean(),
        "final_hamming": hamming.mean(),
        "reward_std": rewards.std(dim=1, unbiased=False).mean(),
        "reward_range": (
            rewards.max(dim=1).values - rewards.min(dim=1).values
        ).mean(),
    }


class SMDMRL:
    """Mixin implementing the paper's single-branch GRPO objective."""

    def _training_step_rl(self, batch: Batch) -> None:
        optimizer = self.optimizers()
        scheduler = self.lr_schedulers()

        self._freeze_mddm(True)
        self._set_mddm_mode(False)
        self._set_rpm_stage(adaptive_trainable=True)

        buffer, diagnostics = self._rollout_branches(batch)
        self.log_dict(
            {f"RL/{key}": value for key, value in diagnostics.items()},
            on_step=True,
            logger=True,
            sync_dist=True,
        )

        buffer_size = buffer["batch_size"] * buffer["group_size"]
        chunks = max(int(self.grpo_steps_per_generation), 1)
        chunk_size = max(buffer_size // chunks, 1)
        total_loss = torch.zeros((), device=self.device)

        for _ in range(self.grpo_num_iterations):
            for start in range(0, buffer_size, chunk_size):
                end = min(start + chunk_size, buffer_size)
                loss = self._update_adaptive_policy(
                    buffer, start, end, scale=chunks
                )
                self.manual_backward(loss)
                total_loss = total_loss + loss.detach()
            optimizer.step()
            optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()
        self.log(
            "RL/loss",
            total_loss / self.grpo_num_iterations,
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        return None

    @staticmethod
    def _delta_pearson_reward(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        controls: torch.Tensor | None,
    ) -> torch.Tensor:
        if controls is None:
            controls = torch.zeros_like(predictions)
        predicted_delta = predictions.float() - controls.float()
        target_delta = targets.float() - controls.float()
        predicted_delta -= predicted_delta.mean(dim=1, keepdim=True)
        target_delta -= target_delta.mean(dim=1, keepdim=True)
        return F.cosine_similarity(
            predicted_delta, target_delta, dim=1, eps=1e-8
        )

    def _rollout_branches(
        self,
        batch: Batch,
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        if self._reference_rpm is None:
            raise RuntimeError("GRPO requires a frozen reference RPM.")
        if self.grpo_group_size < 2:
            raise ValueError("GRPO requires at least two branches per input.")

        (
            observed_expression,
            control_expression,
            perturbation,
            covariates,
            _embeddings,
            original_expression,
            bin_edges,
            gene_ids,
            _gene_ids_original,
        ) = self.unpack_batch(batch)

        batch_size, sequence_length = observed_expression.shape
        group_size = self.grpo_group_size
        device = observed_expression.device
        branch_step_index = self.grpo_branch_step - 1

        covariate_tensor = None
        covariates_on_device = None
        if covariates:
            covariates_on_device = {
                key: value.to(device) for key, value in covariates.items()
            }
            values = list(covariates_on_device.values())
            if values:
                covariate_tensor = torch.cat(values, dim=1)

        tokens = torch.full(
            (batch_size, sequence_length),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        revealed = torch.zeros_like(tokens, dtype=torch.bool)
        condition = build_condition_vec(
            perturbation,
            covariates_on_device,
            inject_covariates=self.inject_covariates,
            n_perts=self.n_perts,
            n_total_covariates=self.n_total_covariates,
            device=device,
        )

        with torch.no_grad():
            # Generate one shared prefix per input cell.
            for step_index in range(branch_step_index):
                mddm_logits = self(
                    gene_ids,
                    tokens,
                    control_expression,
                    condition,
                )
                reference_logits = self._reference_rpm(
                    tokens,
                    perturbation,
                    covariate_tensor,
                ).masked_fill(revealed, -float("inf"))
                step_size = reveal_size_at_step(
                    sequence_length,
                    self.predict_num_iters,
                    step_index,
                )
                next_indices = torch.topk(
                    reference_logits,
                    k=step_size,
                    dim=-1,
                ).indices
                reveal = torch.zeros_like(revealed)
                reveal.scatter_(1, next_indices, True)
                reveal &= ~revealed
                sampled_tokens = sample(
                    mddm_logits,
                    temperature=self.sample_temperature,
                ).squeeze(-1)
                tokens = torch.where(reveal, sampled_tokens, tokens)
                revealed |= reveal

            # Repeat only after the shared prefix, then sample K branch actions.
            branch_state = tokens.repeat_interleave(group_size, dim=0)
            tokens = branch_state.clone()
            revealed = revealed.repeat_interleave(group_size, dim=0)
            gene_ids = gene_ids.repeat_interleave(group_size, dim=0)
            perturbation = perturbation.repeat_interleave(group_size, dim=0)
            controls = (
                control_expression.repeat_interleave(group_size, dim=0)
                if control_expression is not None
                else None
            )
            targets = (
                original_expression.float().repeat_interleave(group_size, dim=0)
                if original_expression is not None
                else None
            )
            repeated_bin_edges = (
                bin_edges.repeat_interleave(group_size, dim=0)
                if bin_edges is not None
                else None
            )
            repeated_covariates = (
                {
                    key: value.repeat_interleave(group_size, dim=0)
                    for key, value in covariates_on_device.items()
                }
                if covariates_on_device is not None
                else None
            )
            covariate_tensor = (
                covariate_tensor.repeat_interleave(group_size, dim=0)
                if covariate_tensor is not None
                else None
            )
            condition = build_condition_vec(
                perturbation,
                repeated_covariates,
                inject_covariates=self.inject_covariates,
                n_perts=self.n_perts,
                n_total_covariates=self.n_total_covariates,
                device=device,
            )

            mddm_logits = self(gene_ids, tokens, controls, condition)
            policy_logits = self.rpm(
                tokens,
                perturbation,
                covariate_tensor,
            ).masked_fill(revealed, -float("inf"))
            probabilities = F.softmax(
                policy_logits / max(self.rpm_rollout_temperature, 1e-6),
                dim=-1,
            )
            branch_size = reveal_size_at_step(
                sequence_length,
                self.predict_num_iters,
                branch_step_index,
            )
            selected = torch.multinomial(
                probabilities,
                num_samples=branch_size,
                replacement=False,
            )
            old_log_probability = ordered_subset_log_probability(
                probabilities, selected
            )
            reveal = torch.zeros_like(revealed)
            reveal.scatter_(1, selected, True)
            sampled_tokens = sample(
                mddm_logits, temperature=self.sample_temperature
            ).squeeze(-1)
            tokens = torch.where(reveal, sampled_tokens, tokens)
            revealed |= reveal

            for step_index in range(
                branch_step_index + 1,
                self.predict_num_iters,
            ):
                mddm_logits = self(gene_ids, tokens, controls, condition)
                reference_logits = self._reference_rpm(
                    tokens, perturbation, covariate_tensor
                ).masked_fill(revealed, -float("inf"))
                step_size = reveal_size_at_step(
                    sequence_length,
                    self.predict_num_iters,
                    step_index,
                )
                next_indices = torch.topk(
                    reference_logits, k=step_size, dim=-1
                ).indices
                reveal = torch.zeros_like(revealed)
                reveal.scatter_(1, next_indices, True)
                reveal &= ~revealed
                sampled_tokens = sample(
                    mddm_logits, temperature=self.sample_temperature
                ).squeeze(-1)
                tokens = torch.where(reveal, sampled_tokens, tokens)
                revealed |= reveal

        if targets is None or repeated_bin_edges is None:
            raise RuntimeError(
                "GRPO training requires original expression and bin edges."
            )
        predictions = indices_to_values(tokens.long(), repeated_bin_edges)
        rewards = self._delta_pearson_reward(predictions, targets, controls)
        advantages = normalize_group_rewards(rewards, batch_size, group_size)
        diagnostics = {
            "branch_step": rewards.new_tensor(float(self.grpo_branch_step)),
            "reward": rewards.mean(),
            "advantage_abs": advantages.abs().mean(),
            **branch_diagnostics(
                selected,
                tokens,
                rewards,
                batch_size,
                group_size,
                sequence_length,
            ),
        }
        buffer = {
            "batch_size": batch_size,
            "group_size": group_size,
            "perturbation": perturbation,
            "covariates": covariate_tensor,
            "state": branch_state,
            "selected": selected,
            "old_log_probability": old_log_probability,
            "advantage": advantages,
        }
        return buffer, diagnostics

    def _update_adaptive_policy(
        self,
        buffer: dict,
        start: int,
        end: int,
        scale: int,
    ) -> torch.Tensor:
        perturbation = buffer["perturbation"][start:end]
        covariates = (
            buffer["covariates"][start:end]
            if buffer["covariates"] is not None
            else None
        )
        state = buffer["state"][start:end]
        selected = buffer["selected"][start:end]
        old_log_probability = buffer["old_log_probability"][start:end]
        advantage = buffer["advantage"][start:end]
        unavailable = state != self.mask_token_id
        temperature = max(float(self.rpm_rollout_temperature), 1e-6)

        current_logits = self.rpm(state, perturbation, covariates)
        current_probabilities = F.softmax(
            current_logits.masked_fill(unavailable, -float("inf")) / temperature,
            dim=-1,
        )
        current_log_probability = ordered_subset_log_probability(
            current_probabilities, selected
        )
        with torch.no_grad():
            reference_logits = self._reference_rpm(
                state, perturbation, covariates
            )
        kl = categorical_kl(
            current_logits,
            reference_logits,
            unavailable,
            temperature,
        ).mean()
        policy_loss = clipped_grpo_loss(
            current_log_probability,
            old_log_probability,
            advantage,
            self.grpo_clip_epsilon,
        )

        with torch.no_grad():
            ratio = (current_log_probability - old_log_probability).exp()
            clipped = ratio.clamp(
                1.0 - self.grpo_clip_epsilon,
                1.0 + self.grpo_clip_epsilon,
            )
            self.log("RL/ratio", ratio.mean(), on_step=True, sync_dist=True)
            self.log(
                "RL/clip_fraction",
                (ratio != clipped).float().mean(),
                on_step=True,
                sync_dist=True,
            )
            self.log("RL/kl", kl, on_step=True, sync_dist=True)

        return (policy_loss + self.grpo_kl_coefficient * kl) / scale
