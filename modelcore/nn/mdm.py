import torch
import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Literal, Type
from typing_extensions import Self

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning_utilities.core.imports import RequirementCache
from typing_extensions import Self
from xformers.ops import SwiGLU
from xformers.ops import memory_efficient_attention

from flash_attn.layers.rotary import apply_rotary_emb_func


KVCache = Tuple[torch.Tensor, torch.Tensor]
FlashAttention2Available = RequirementCache("flash-attn>=2.0.0.post1")

if FlashAttention2Available:
    from flash_attn import flash_attn_func

def find_multiple(n: int, k: int) -> int:
    assert k > 0
    if n % k == 0:
        return n
    return n + k - (n % k)

@dataclass
class Config:
    org: str = "Lightning-AI"
    name: str = "lit-GPT"
    block_size: int = 4096
    vocab_size: int = 50254
    padding_multiple: int = 512
    padded_vocab_size: Optional[int] = None
    n_layer: int = 16
    n_control_layer: int = 2
    n_head: int = 32
    n_embd: int = 4096
    n_adaLN_embed: int = 128
    #DEPRECATED
    attn_dropout: float = 0.0
    #DEPRECATED
    path_drop_rate: float = 0.0
    rotary_percentage: float = 0.25
    parallel_residual: bool = True
    bias: bool = True
    # to use multi-head attention (MHA), set this to `n_head` (default)
    # to use multi-query attention (MQA), set this to 1
    # to use grouped-query attention (GQA), set this to a value in between
    # Example with `n_head=4`
    # ┌───┐┌───┐┌───┐┌───┐     ┌───┐    ┌───┐             ┌───┐
    # │ v ││ v ││ v ││ v │     │ v │    │ v │             │ v │
    # └───┘└───┘└───┘└───┘     └───┘    └───┘             └───┘
    #   │    │    │    │         │        │                 │
    # ┌───┐┌───┐┌───┐┌───┐     ┌───┐    ┌───┐             ┌───┐
    # │ k ││ k ││ k ││ k │     │ k │    │ k │             │ k │
    # └───┘└───┘└───┘└───┘     └───┘    └───┘             └───┘
    #   │    │    │    │      ┌──┴──┐  ┌──┴──┐      ┌────┬──┴─┬────┐
    # ┌───┐┌───┐┌───┐┌───┐  ┌───┐┌───┐┌───┐┌───┐  ┌───┐┌───┐┌───┐┌───┐
    # │ q ││ q ││ q ││ q │  │ q ││ q ││ q ││ q │  │ q ││ q ││ q ││ q │
    # └───┘└───┘└───┘└───┘  └───┘└───┘└───┘└───┘  └───┘└───┘└───┘└───┘
    # ◀──────────────────▶  ◀──────────────────▶  ◀──────────────────▶
    #         MHA                    GQA                   MQA
    #   n_query_groups=4       n_query_groups=2      n_query_groups=1
    #
    # credit https://arxiv.org/pdf/2305.13245.pdf
    n_query_groups: Optional[int] = None
    shared_attention_norm: bool = False
    _norm_class: Literal["LayerNorm", "RMSNorm"] = "LayerNorm"
    norm_eps: float = 1e-5
    _mlp_class: Literal["GptNeoxMLP", "LLaMAMLP"] = "GptNeoxMLP"
    intermediate_size: Optional[int] = None
    condense_ratio: int = 1

    def __post_init__(self):
        # error checking
        assert self.n_embd % self.n_head == 0
        # vocab size should be a power of 2 to be optimal on hardware. compute the closest value
        if self.padded_vocab_size is None:
            self.padded_vocab_size = find_multiple(self.vocab_size, self.padding_multiple)
        # compute the number of query groups
        if self.n_query_groups is not None:
            assert self.n_head % self.n_query_groups == 0
        else:
            self.n_query_groups = self.n_head
        # compute the intermediate size for MLP if not set
        if self.intermediate_size is None:
            if self._mlp_class == "LLaMAMLP":
                raise ValueError("The config needs to set the `intermediate_size`")
            self.intermediate_size = 4 * self.n_embd

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_name(cls, name: str, **kwargs: Any) -> Self:
        conf_dict = name_to_config[name].copy()
        conf_dict.update(kwargs)
        return cls(**conf_dict)

    @property
    def mlp_class(self) -> Type:
        # `self._mlp_class` cannot be the type to keep the config json serializable
        if self._mlp_class == "GptNeoxMLP":
            return GptNeoxMLP
        elif self._mlp_class == "LLaMAMLP":
            return LLaMAMLP
        raise ImportError("Failed to find the MLP class")

    @property
    def norm_class(self) -> Type:
        # `self._norm_class` cannot be the type to keep the config json serializable
        if self._norm_class == "RMSNorm":
            return RMSNorm
        elif self._norm_class == "FusedRMSNorm":
            return FusedRMSNorm
        return getattr(torch.nn, self._norm_class)
    
CONFIG_PRESETS = [
    dict(
        name="SMDM_Cell",
        block_size=2048,
        vocab_size=32000,
        padding_multiple=64,
        n_layer=8,
        n_control_layer=2,
        n_head=8,
        n_embd=512,
        attn_dropout=0.1,
        path_drop_rate=0.06,
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        _norm_class="FusedRMSNorm",
        norm_eps=1e-5,
        _mlp_class="LLaMAMLP",
        intermediate_size=2048,
        n_query_groups=8,
    ),
    dict(
        name="SMDM_Cell_Small",
        block_size=2048,
        vocab_size=32000,
        padding_multiple=64,
        n_layer=10,
        n_control_layer=2,
        n_head=8,
        n_embd=512,
        attn_dropout=0.1,
        path_drop_rate=0.06,
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        _norm_class="FusedRMSNorm",
        norm_eps=1e-5,
        _mlp_class="LLaMAMLP",
        intermediate_size=2048,
        n_query_groups=8,
    ),
    dict(
        name="SMDM_Cell_Base",
        block_size=2048,
        vocab_size=32000,
        padding_multiple=64,
        n_layer=10,
        n_control_layer=3,
        n_head=10,
        n_embd=640,
        attn_dropout=0.1,
        path_drop_rate=0.1,
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        _norm_class="FusedRMSNorm",
        norm_eps=1e-5,
        _mlp_class="LLaMAMLP",
        intermediate_size=2560,
        n_query_groups=10,
    ),
    dict(
        name="SMDM_Cell_Medium",
        block_size=2048,
        vocab_size=32000,
        padding_multiple=64,
        n_layer=12,
        n_control_layer=4,
        n_head=12,
        n_embd=768,
        attn_dropout=0.1,
        path_drop_rate=0.1,
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        _norm_class="FusedRMSNorm",
        norm_eps=1e-5,
        _mlp_class="LLaMAMLP",
        intermediate_size=3072,
        n_query_groups=12,
    ),
]
name_to_config = {config["name"]: config for config in CONFIG_PRESETS}


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    
    keep_prob = 1 - drop_prob
    # Work with any number of dimensions, focusing on batch dim (0)
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) 
    
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    
    # CRITICAL: Scale the output so expected value remains the same
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

from flash_attn.ops.triton.layer_norm import RMSNorm as FusedRMSNorm
class RMSNorm(torch.nn.Module):
    """Root Mean Square Layer Normalization.

    Derived from https://github.com/bzhangGo/rmsnorm/blob/master/rmsnorm_torch.py. BSD 3-Clause License:
    https://github.com/bzhangGo/rmsnorm/blob/master/LICENSE.
    """

    def __init__(self, size: int, dim: int = -1, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size))
        self.eps = eps
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NOTE: the original RMSNorm paper implementation is not equivalent
        norm_x = torch.mean(x * x, dim=self.dim, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        return self.weight * x_normed

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)
        
class GptNeoxMLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias)
        self.proj = nn.Linear(config.intermediate_size, config.n_embd, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = torch.nn.functional.gelu(x)
        return self.proj(x)

class LLaMAMLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        # self.fc_1 = nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias)
        # self.fc_2 = nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias)
        # self.proj = nn.Linear(config.intermediate_size, config.n_embd, bias=config.bias)
        self.swiglu = SwiGLU(config.n_embd, config.intermediate_size, bias=False, _pack_weights=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x_fc_1 = self.fc_1(x)
        # x_fc_2 = self.fc_2(x)
        # x = torch.nn.functional.silu(x_fc_1) * x_fc_2
        # return self.proj(x)
        return self.swiglu(x)

def scaled_dot_product_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, dropout_p: float = 0.0, scale: Optional[float] = None, is_casual = False
    ):
        scale = scale or 1 / math.sqrt(q.shape[-1])

        if (
            attn_mask is None
            and FlashAttention2Available
            and q.device.type == "cuda"
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            return flash_attn_func(q, k, v, dropout_p=dropout_p, softmax_scale=scale, causal=is_casual)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if q.size() != k.size():
             k = k.repeat_interleave(q.shape[1]//k.shape[1], dim=1)
             v = v.repeat_interleave(q.shape[1]//v.shape[1], dim=1)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, scale=scale, is_causal=is_casual
        )
        return y.transpose(1, 2)
    
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class MDMSelfAttentionBlock(nn.Module):
    def __init__(self, 
                 config: Config,
                 attn_drop_rate: float = 0.0,
                 path_drop_rate: float = 0.0
        ) -> None:
        super().__init__()
        self.norm_1 = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.attn = MDMSelfAttention(config, attn_drop_rate)
        if not config.shared_attention_norm:
            self.norm_2 = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.mlp = config.mlp_class(config)
        self.drop_path = DropPath(path_drop_rate) if path_drop_rate > 0.0 else nn.Identity()
        self.config = config
    def forward(
        self,
        x: torch.Tensor,
    ):
        n_1 = self.norm_1(x)
        h = self.attn(n_1)
        if self.config.parallel_residual:
            n_2 = n_1 if self.config.shared_attention_norm else self.norm_2(x)
            x = x + self.drop_path(h) + self.drop_path(self.mlp(n_2))
        else:
            if self.config.shared_attention_norm:
                raise NotImplementedError(
                    "No checkpoint amongst the ones we support uses this configuration"
                    " (non-parallel residual and shared attention norm)."
                )

            x = x + self.drop_path(h)
            x = x + self.drop_path(self.mlp(self.norm_2(x)))
        return x
    
class MDMCrossAttentionBlock(nn.Module):
    def __init__(self, 
                 config: Config,
                 attn_drop_rate: float = 0.0,
                 path_drop_rate: float = 0.0,
                 cross_path_drop_rate: float = 0.0
                 ) -> None:
        super().__init__()
        self.norm_1 = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.self_attn = MDMSelfAttention(config, attn_drop_rate)
        self.norm_2 = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.cross_attn = MDMCrossAttention(config)
        self.norm_3 = config.norm_class(config.n_embd, eps=config.norm_eps)
        self.mlp = config.mlp_class(config)
        self.drop_path = DropPath(path_drop_rate) if path_drop_rate > 0.0 else nn.Identity()
        self.cross_drop_path = DropPath(cross_path_drop_rate) if cross_path_drop_rate > 0.0 else nn.Identity()
        self.config = config
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor
    ):

        n_1 = self.norm_1(x)
        h = self.self_attn(n_1)
        
        x = x + self.drop_path(h)
        n_2 = self.norm_2(x)
        h = self.cross_attn(n_2, context)

        x = x + self.cross_drop_path(h)
        x = x + self.drop_path(self.mlp(self.norm_3(x)))
        return x

class MDMCrossAttention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        
        # Query projection: Source (x) -> All Heads
        # Shape: n_head * head_size
        self.to_q = nn.Linear(config.n_embd, config.n_head * config.head_size, bias=config.bias)

        # Key/Value projection: Context -> KV Heads (Grouped)
        # Shape: 2 * n_query_groups * head_size (2 for Key and Value)
        self.to_kv = nn.Linear(config.n_embd, 2 * config.n_query_groups * config.head_size, bias=config.bias)

        # Output projection
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, T, C) - The sequence doing the attending (e.g., Decoder)
        # context: (B, T_ctx, C) - The sequence being attended to (e.g., Encoder output)
        
        B, T, C = x.size()
        _, T_ctx, _ = context.size()

        # 1. Compute Queries
        q = self.to_q(x) 
        q = q.view(B, T, self.config.n_head, self.config.head_size) # (B, T, n_head, hs)

        # 2. Compute Keys and Values
        kv = self.to_kv(context) 
        # Reshape to separate K and V: (B, T_ctx, 2, n_query_groups, hs)
        kv = kv.view(B, T_ctx, 2, self.config.n_query_groups, self.config.head_size)
        
        # Split K and V
        k, v = kv.unbind(dim=2) # Both are (B, T_ctx, n_query_groups, hs)

        # 3. Flash Attention
        # Flash Attention 2 supports GQA/MQA automatically if q heads > k/v heads.
        # It will broadcast k/v across the query groups.
        scale = 1.0 / math.sqrt(self.config.head_size)
        
        # Note: causal=False is standard for Cross Attention as we usually attend to the full context
        y = scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale, is_casual=False)

        # 4. Re-assemble
        y = y.reshape(B, T, C)

        # 5. Output projection
        y = self.proj(y)

        return y

class MDMSelfAttention(nn.Module):
    def __init__(self, config: Config, attn_drop_rate: float = 0.0) -> None:
        super().__init__()
        shape = (config.n_head + 2 * config.n_query_groups) * config.head_size
        # key, query, value projections for all heads, but in a batch
        self.attn = nn.Linear(config.n_embd, shape, bias=config.bias)
        # output projection
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.config = config
        self.attn_drop_rate = attn_drop_rate

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        qkv = self.attn(x)

        # assemble into a number of query groups to support MHA, MQA and GQA together (see `config.n_query_groups`)
        q_per_kv = self.config.n_head // self.config.n_query_groups
        total_qkv = q_per_kv + 2  # each group has 1+ queries, 1 key, and 1 value
        qkv = qkv.view(B, T, self.config.n_query_groups, total_qkv, self.config.head_size) # (B, T, n_query_groups, total_qkv, hs)
        # qkv = qkv.permute(0, 2, 3, 1, 4)  # (B, n_query_groups, total_qkv, T, hs)

        # split batched computation into three
        q, k, v = qkv.split((q_per_kv, 1, 1), dim=-2)

        # repeat k and v if necessary
        # Peiyuan: we do not need to do this as flash attention 2 already support GQA
        # if self.config.n_query_groups != 1:  # doing this would require a full kv cache with MQA (inefficient!)
        #     # for MHA this is a no-op
        #     k = k.expand(B, self.config.n_query_groups, q_per_kv, T, self.config.head_size)
        #     v = v.expand(B, self.config.n_query_groups, q_per_kv, T, self.config.head_size)

        q = q.reshape(B,  T, -1, self.config.head_size)  # (B, T, nh_q, hs)
        k = k.reshape(B,  T, -1, self.config.head_size)
        v = v.reshape(B,  T, -1, self.config.head_size)

        # n_elem = int(self.config.rotary_percentage * self.config.head_size)

        # q_roped = apply_rope(q[..., :n_elem], cos.repeat(1,2), sin.repeat(1,2))
        # k_roped = apply_rope(k[..., :n_elem], cos.repeat(1,2), sin.repeat(1,2))
        # print( (q_roped - q).sum())
        # q = torch.cat((q_roped, q[..., n_elem:]), dim=-1)
        # k = torch.cat((k_roped, k[..., n_elem:]), dim=-1)

        scale = 1.0 / math.sqrt(self.config.head_size)
        # y = self.scaled_dot_product_attention(q, k, v)
        y = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_rate, scale=scale, is_casual=False)

        y = y.reshape(B, T, C)  # re-assemble all head outputs side by side

        # output projection
        y = self.proj(y)

        return y

class NFPermutation(torch.nn.Module):

    def __init__(self, seq_length: int):
        super().__init__()
        self.seq_length = seq_length

    def forward(self, x: torch.Tensor, dim: int = 1, inverse: bool = False) -> torch.Tensor:
        raise NotImplementedError('Overload me')


class NFPermutationIdentity(NFPermutation):
    def forward(self, x: torch.Tensor, dim: int = 1, inverse: bool = False) -> torch.Tensor:
        return x


class NFPermutationFlip(NFPermutation):
    def forward(self, x: torch.Tensor, dim: int = 1, inverse: bool = False) -> torch.Tensor:
        return x.flip(dims=[dim])

class NFMLP(nn.Module):
    def __init__(self, channels: int, expansion: int):
        super().__init__()
        self.main = torch.nn.Sequential(
            torch.nn.Linear(channels, channels * expansion),
            torch.nn.GELU(),
            torch.nn.Linear(channels * expansion, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)

class NFAttention(nn.Module):
    def __init__(self, in_channels: int, head_channels: int):
        assert in_channels % head_channels == 0
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.qkv = nn.Linear(in_channels, in_channels * 3)
        self.proj = nn.Linear(in_channels, in_channels)
        self.num_heads = in_channels // head_channels
        self.sqrt_scale = head_channels ** (-0.25)
        self.sample = False
        self.k_cache: dict[str, list[torch.Tensor]] = {'cond': [], 'uncond': []}
        self.v_cache: dict[str, list[torch.Tensor]] = {'cond': [], 'uncond': []}

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, temp: float = 1.0, which_cache: str = 'cond'
    ) -> torch.Tensor:
        B, T, C = x.size()
        x = self.norm(x.float()).type(x.dtype)
        q, k, v = self.qkv(x).reshape(B, T, 3 * self.num_heads, -1).transpose(1, 2).chunk(3, dim=1)  # (b, h, t, d)

        if self.sample:
            self.k_cache[which_cache].append(k)
            self.v_cache[which_cache].append(v)
            k = torch.cat(self.k_cache[which_cache], dim=2)  # note that sequence dimension is now 2
            v = torch.cat(self.v_cache[which_cache], dim=2)

        scale = self.sqrt_scale**2 / temp
        if mask is not None:
            mask = mask.bool()
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        x = x.transpose(1, 2).reshape(B, T, C)
        x = self.proj(x)
        return x
    
class NFFinalLayer(torch.nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, channels, out_channels):
        super().__init__()
        self.norm_final = torch.nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.linear = torch.nn.Linear(channels, out_channels, bias=True)
        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.SiLU(),
            torch.nn.Linear(channels, 2 * channels, bias=True)
        )

        # Zero-out output layers:
        torch.nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        torch.nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        torch.nn.init.constant_(self.linear.weight, 0)
        torch.nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, y):
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
    
class NFTransformerBlock(nn.Module):
    def __init__(self, channels: int, head_channels: int, expansion: int = 4):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.attention = NFAttention(channels, head_channels)
        self.norm2 = torch.nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.mlp = NFMLP(channels, expansion)
        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.SiLU(),
            torch.nn.Linear(channels, 6 * channels, bias=True)
        )

        # Zero-out adaLN modulation layers:
        torch.nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        torch.nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor,
        attn_mask: torch.Tensor | None = None, attn_temp: float = 1.0, which_cache: str = 'cond'
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attention(modulate(self.norm1(x), shift_msa, scale_msa), attn_mask, attn_temp, which_cache)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x