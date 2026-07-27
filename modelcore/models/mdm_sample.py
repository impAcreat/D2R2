import torch
from typing import Optional


def multinomial_num_samples_1(probs: torch.Tensor) -> torch.Tensor:
    original_shape = probs.shape
    if torch.compiler.is_compiling():
        # Faster alternative to `torch.multinomial(probs, num_samples=1)` that
        # is also CUDAGraph friendly.
        distribution = torch.empty_like(probs).exponential_(1)
        return torch.argmax(probs / distribution, dim=-1, keepdim=True)
    return torch.multinomial(
        probs.view(-1, original_shape[-1]), num_samples=1
    ).view(original_shape[:-1] + (1,))


def sample_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=False)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
    # Keep at least one token.
    sorted_indices_to_remove[-1:] = 0
    indices_to_remove = sorted_indices_to_remove.scatter(
        0, sorted_indices, sorted_indices_to_remove
    )
    return logits.masked_fill(indices_to_remove, float("-inf"))


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample tokens, using deterministic argmax when temperature is zero.

    Previously ``temperature=0`` still sampled because the default
    ``top_p=1`` kept the multinomial branch active.  That made the public
    temperature knob unable to request greedy decoding.
    """
    if top_p < 0.0 or top_p > 1.0:
        raise ValueError(f"top_p must be in [0, 1], got {top_p}")
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None:
        values, indices = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = torch.full_like(logits, float("-inf")).scatter_(
            -1, indices, values
        )
    logits = logits / temperature
    if top_p < 1.0:
        logits = sample_top_p(logits, top_p)
    probs = torch.nn.functional.softmax(logits, dim=-1)
    return multinomial_num_samples_1(probs)
