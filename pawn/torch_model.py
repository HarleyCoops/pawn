"""Pawn on PyTorch.

Same network as the MLX original: 8 pre-norm blocks, width 96, 4 heads,
QK-norm, SwiGLU, a shared bank of 16 Geometric Attention Bias templates,
and a bilinear from/to policy head plus a value head.

Checkpoint dtypes are preserved. The shipped weights store transformer blocks
and the template bank in bfloat16 and embeddings, the final norm, and the
heads in float32. The forward follows that split: embeddings are added in
float32, blocks run in the block weight dtype, and the norm and heads run in
the head dtype. Policy logits are indexed from_square * 64 + to_square, from
the side to move.
"""

import json
import math
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from pawn.board import N_CASTLE, N_EP, N_PIECE
from pawn.config import Config


def default_device() -> torch.device:
    """CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mlx_linear(in_features: int, out_features: int, bias: bool) -> nn.Linear:
    """Uniform(-1/sqrt(in), 1/sqrt(in)), matching mlx.nn.Linear (weight and bias)."""
    layer = nn.Linear(in_features, out_features, bias=bias)
    bound = 1.0 / math.sqrt(in_features)
    nn.init.uniform_(layer.weight, -bound, bound)
    if bias:
        nn.init.uniform_(layer.bias, -bound, bound)
    return layer


def _mlx_embedding(num: int, dim: int) -> nn.Embedding:
    """Normal with std 1/sqrt(dim), matching mlx.nn.Embedding."""
    emb = nn.Embedding(num, dim)
    nn.init.normal_(emb.weight, mean=0.0, std=math.sqrt(1.0 / dim))
    return emb


class RMSNorm(nn.Module):
    """Root-mean-square norm. The mean of squares is accumulated in float32, as in MLX."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        var = x32.pow(2).mean(dim=-1, keepdim=True)
        x32 = x32 * torch.rsqrt(var + self.eps)
        return (x32 * self.weight.float()).to(dtype)


class LayerNorm(nn.Module):
    """Layer norm with float32 statistics, eps 1e-5, affine weight and bias."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps)
        return y.to(dtype)


class GAB(nn.Module):
    """Per-layer mixer over the shared 64x64 template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = _mlx_linear(64 * cfg.gab_pool, cfg.gab_hidden, bias=True)
        self.norm1 = LayerNorm(cfg.gab_hidden)
        self.mix = _mlx_linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates, bias=True)
        self.norm2 = LayerNorm(cfg.gab_templates)

    def forward(self, x: torch.Tensor, templates: nn.Linear) -> torch.Tensor:
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).to(dtype=x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.dim % cfg.heads != 0:
            raise ValueError(f"dim {cfg.dim} must be divisible by heads {cfg.heads}")
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.scale = (d // h) ** -0.5
        self.n1 = RMSNorm(d)
        self.qkv = _mlx_linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(d // h)
        self.kn = RMSNorm(d // h)
        self.proj = _mlx_linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = _mlx_linear(d, 2 * hid, bias=False)
        self.down = _mlx_linear(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor, templates: nn.Linear | None) -> torch.Tensor:
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        a = _attend(q, k, v, bias, self.scale)
        x = x + self.proj(a.permute(0, 2, 1, 3).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None, scale: float) -> torch.Tensor:
    """Scaled dot-product attention. Scores are accumulated in float32, then cast back.

    MLX's SDPA adds `bias` to the scaled scores. Float32 scores keep the bf16
    activations from flushing small geometric biases, and match the reference
    logits of the shipped checkpoint.
    """
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if bias is not None:
        scores = scores + bias.float()
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v.float()).to(dtype=q.dtype)


class Pawn(nn.Module):
    """Encoder-only chess transformer.

    forward(boards, aux) -> (policy_logits, value_logit)
        boards: (B, 64) integer piece ids, side-to-move perspective
        aux: (B, 2) integer (castling bucket, en-passant file)
        policy_logits: (B, 4096) float, index = from_square * 64 + to_square
        value_logit: (B,) float, side-to-move win logit (apply sigmoid for a probability)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.gab and cfg.dim % cfg.gab_pool != 0:
            raise ValueError(f"dim {cfg.dim} must be divisible by gab_pool {cfg.gab_pool}")
        self.cfg = cfg
        d = cfg.dim
        self.piece = _mlx_embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = _mlx_embedding(N_CASTLE, d)
        self.ep = _mlx_embedding(N_EP, d)
        if cfg.gab:
            self.templates: nn.Linear | None = _mlx_linear(cfg.gab_templates, 64 * 64, bias=True)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = RMSNorm(d)
        self.pq = _mlx_linear(d, cfg.policy_dim, bias=True)
        self.pk = _mlx_linear(d, cfg.policy_dim, bias=True)
        self.v1 = _mlx_linear(d, cfg.value_dim, bias=True)
        self.v2 = _mlx_linear(64 * cfg.value_dim, 64, bias=True)
        self.v3 = _mlx_linear(64, 1, bias=True)

    @property
    def device(self) -> torch.device:
        return self.piece.weight.device

    def forward(self, boards: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(boards) or not torch.is_tensor(aux):
            raise TypeError("Pawn.forward expects torch tensors; use forward_numpy for numpy arrays")
        x = self.piece(boards.long()) + self.square
        x = x + (self.castle(aux[:, 0].long()) + self.ep(aux[:, 1].long()))[:, None]
        x = x.to(dtype=self.blocks[0].qkv.weight.dtype)
        for block in self.blocks:
            x = block(x, self.templates)
        # Heads stay in their own dtype (float32 in the shipped weights). bf16 cannot resolve logits past 100.
        x = self.norm(x.to(dtype=self.pq.weight.dtype))
        pol = torch.matmul(self.pq(x), self.pk(x).transpose(-1, -2)) * (self.cfg.policy_dim**-0.5)
        B = x.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
        return pol.reshape(B, -1), self.v3(v).squeeze(-1)

    @torch.no_grad()
    def forward_numpy(self, pieces: np.ndarray, aux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Numpy int arrays in, float32 numpy out. Moves inputs onto model.device."""
        device = self.device
        boards = torch.from_numpy(np.ascontiguousarray(pieces)).to(device)
        aux_t = torch.from_numpy(np.ascontiguousarray(aux)).to(device)
        pol, val = self(boards, aux_t)
        return pol.float().cpu().numpy(), val.float().cpu().numpy()


def apply_compute_dtype(model: Pawn) -> None:
    """Cast blocks and the shared template bank to bfloat16. Leave embeddings and heads in float32."""
    _cast_module(model.blocks, torch.bfloat16)
    if model.templates is not None:
        _cast_module(model.templates, torch.bfloat16)


def _cast_module(module: nn.Module, dtype: torch.dtype) -> None:
    for child in module.modules():
        for name, param in list(child.named_parameters(recurse=False)):
            if param.dtype != dtype:
                setattr(child, name, nn.Parameter(param.detach().to(dtype), requires_grad=param.requires_grad))


def _replace_parameter(root: nn.Module, qualified: str, dtype: torch.dtype) -> None:
    parts = qualified.split(".")
    module = root
    for part in parts[:-1]:
        module = getattr(module, part)
    name = parts[-1]
    old = getattr(module, name)
    setattr(module, name, nn.Parameter(old.detach().to(dtype), requires_grad=old.requires_grad))


class FP32Master:
    """Float32 copies of every parameter. The forward model keeps the compute dtypes.

    Optimizers step these copies. `push` writes them back, rounding blocks and
    templates to bfloat16, which is the split the MLX loop used.
    """

    def __init__(self, model: Pawn):
        self.model = model
        self.params = {name: param.detach().float().clone() for name, param in model.named_parameters()}
        apply_compute_dtype(model)
        self.push()

    @torch.no_grad()
    def push(self) -> None:
        for name, param in self.model.named_parameters():
            src = self.params[name]
            if param.dtype == src.dtype:
                param.copy_(src)
            else:
                param.copy_(src.to(dtype=param.dtype))

    def grads(self) -> dict[str, torch.Tensor]:
        out = {}
        for name, param in self.model.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"missing gradient for {name}")
            out[name] = param.grad.detach().float()
        return out


def save(model: Pawn, path: str) -> None:
    tensors = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(tensors, path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(model.cfg), f)


def load(path: str, device: str | torch.device | None = None) -> Pawn:
    with open(path + ".json") as f:
        model = Pawn(Config(**json.load(f)))
    state = load_file(path + ".safetensors")
    own = dict(model.named_parameters())
    missing = [key for key in own if key not in state]
    unexpected = [key for key in state if key not in own]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the model: missing={missing} unexpected={unexpected}")
    for name, tensor in state.items():
        if own[name].dtype != tensor.dtype:
            _replace_parameter(model, name, tensor.dtype)
    model.load_state_dict(state)
    model.to(torch.device(device) if device is not None else default_device())
    model.eval()
    return model
