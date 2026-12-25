"""Core architectures (Dense GPT up to 1.007B & active-matched MoEGPT) and three formal MDL bit-length estimators for Series P18."""
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

V = 128
LENGTH = 12
BATCH = 256
SIZES = {"small": (384, 6), "medium": (768, 12), "big": (2048, 20)}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def model_signature(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Block(nn.Module):
    def __init__(self, w: int, layers: int):
        super().__init__()
        self.heads = w // 64
        self.l1 = nn.LayerNorm(w)
        self.l2 = nn.LayerNorm(w)
        self.inp = nn.Linear(w, w * 3, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.up = nn.Linear(w, 4 * w, bias=False)
        self.down = nn.Linear(4 * w, w, bias=False)
        for m in (self.out, self.down):
            with torch.no_grad():
                m.weight.mul_((2 * layers) ** -0.5)

    def attn_forward(self, x):
        b, t, w = x.shape
        q, k, v = self.inp(self.l1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(a.transpose(1, 2).reshape(b, t, w))

    def mlp_forward(self, y):
        return self.down(F.gelu(self.up(self.l2(y)), approximate="tanh"))

    def forward(self, x):
        y = x + self.attn_forward(x)
        return y + self.mlp_forward(y)


class GPT(nn.Module):
    def __init__(self, w: int, n: int, max_len: int = LENGTH):
        super().__init__()
        self.width = w
        self.depth = n
        self.max_len = max_len
        self.word = nn.Embedding(V, w)
        self.position = nn.Parameter(torch.randn(max_len, w) * 0.3)
        self.layers = nn.ModuleList(Block(w, n) for _ in range(n))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, V, bias=False)
        nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))

    def forward_seq(self, x):
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def repr(self, x):
        return self.forward_seq(x)[:, -1]

    def forward(self, x):
        return self.head(self.repr(x))


class SparseMoEMLP(nn.Module):
    """Active-parameter-matched MoE block: shared_expert (512) + top-2 of 8 routed experts (512) = 1536 active hidden units (= 4*384)."""
    def __init__(self, w: int, layers: int, n_experts: int = 8, top_k: int = 2, expert_dim: int = 512):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.gate = nn.Linear(w, n_experts, bias=False)
        self.shared_up = nn.Linear(w, expert_dim, bias=False)
        self.shared_down = nn.Linear(expert_dim, w, bias=False)
        self.routed_up = nn.ModuleList(nn.Linear(w, expert_dim, bias=False) for _ in range(n_experts))
        self.routed_down = nn.ModuleList(nn.Linear(expert_dim, w, bias=False) for _ in range(n_experts))
        scale = (2 * layers) ** -0.5
        with torch.no_grad():
            self.shared_down.weight.mul_(scale)
            for m in self.routed_down:
                m.weight.mul_(scale)
        self.ablate_experts: set[int] = set()
        self.ablate_shared: bool = False
        self.last_aux_loss = None
        self.last_top_indices = None

    def forward(self, h):
        b, t, w = h.shape
        flat = h.reshape(-1, w)
        logits = self.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        # Switch-style load-balancing auxiliary loss so all experts participate during learning
        mask_one = F.one_hot(top_idx[:, 0], num_classes=self.n_experts).float().mean(dim=0)
        mean_prob = probs.mean(dim=0)
        self.last_aux_loss = (self.n_experts * (mask_one * mean_prob).sum())
        self.last_top_indices = top_idx.view(b, t, self.top_k).detach()

        if self.ablate_shared:
            out = torch.zeros((flat.size(0), flat.size(1)), device=flat.device, dtype=torch.float32)
        else:
            out = self.shared_down(F.gelu(self.shared_up(flat), approximate="tanh")).float()

        for e in range(self.n_experts):
            if e in self.ablate_experts:
                continue
            hit = (top_idx == e)
            if not hit.any():
                continue
            weights = (top_vals * hit.float()).sum(dim=-1, keepdim=True)
            nz = weights.squeeze(-1) > 0
            sub = flat[nz]
            ey = self.routed_down[e](F.gelu(self.routed_up[e](sub), approximate="tanh")).float()
            out[nz] = out[nz] + weights[nz] * ey
        return out.to(h.dtype).view(b, t, w)


class MoEBlock(nn.Module):
    def __init__(self, w: int, layers: int, n_experts: int = 8, top_k: int = 2, expert_dim: int = 512):
        super().__init__()
        self.heads = w // 64
        self.l1 = nn.LayerNorm(w)
        self.l2 = nn.LayerNorm(w)
        self.inp = nn.Linear(w, w * 3, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        with torch.no_grad():
            self.out.weight.mul_((2 * layers) ** -0.5)
        self.moe = SparseMoEMLP(w, layers, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
        self.ablate_attn: bool = False

    def attn_forward(self, x):
        if self.ablate_attn:
            return torch.zeros_like(x)
        b, t, w = x.shape
        q, k, v = self.inp(self.l1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(a.transpose(1, 2).reshape(b, t, w))

    def forward(self, x):
        y = x + self.attn_forward(x)
        return y + self.moe(self.l2(y))


class MoEGPT(nn.Module):
    def __init__(self, w: int = 384, n: int = 6, n_experts: int = 8, top_k: int = 2, expert_dim: int = 512):
        super().__init__()
        self.width = w
        self.depth = n
        self.n_experts = n_experts
        self.word = nn.Embedding(V, w)
        self.position = nn.Parameter(torch.randn(LENGTH, w) * 0.3)
        self.layers = nn.ModuleList(MoEBlock(w, n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim) for _ in range(n))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, V, bias=False)
        nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))

    def aux_loss(self):
        losses = [blk.moe.last_aux_loss for blk in self.layers if blk.moe.last_aux_loss is not None]
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.head.weight.device)

    def repr(self, x):
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        for layer in self.layers:
            h = layer(h)
        return self.norm(h[:, -1])

    def forward(self, x):
        return self.head(self.repr(x))


class LowRankDeltaLinear(nn.Module):
    """Fixed-architecture low-rank delta parameterization W = W0 + scale * (B @ A)."""
    def __init__(self, base_linear: nn.Linear, rank: int = 16, scale: float = 1.0):
        super().__init__()
        w0 = base_linear.weight.detach().clone()
        self.register_buffer("w0", w0)
        out_f, in_f = w0.shape
        self.rank = min(rank, out_f, in_f)
        self.scale = scale
        self.A = nn.Parameter(torch.empty(self.rank, in_f, device=w0.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, self.rank, device=w0.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def effective_weight(self):
        return self.w0 + self.scale * (self.B @ self.A)

    def forward(self, x):
        w = self.effective_weight().to(x.dtype)
        return F.linear(x, w)


def wrap_gpt_lowrank(model: GPT, rank: int = 16):
    """Replace block Linear modules with LowRankDeltaLinear anchored at initial weights; collapse back to standard GPT after training."""
    for blk in model.layers:
        for attr in ("inp", "out", "up", "down"):
            setattr(blk, attr, LowRankDeltaLinear(getattr(blk, attr), rank=rank))
    return model


def materialize_lowrank_to_dense(lowrank_model: GPT, template_dense: GPT) -> GPT:
    """Copy effective weights of a LowRank-wrapped GPT back into a standard dense GPT for identical MDL evaluation."""
    with torch.no_grad():
        template_dense.word.weight.copy_(lowrank_model.word.weight)
        template_dense.position.copy_(lowrank_model.position)
        template_dense.norm.weight.copy_(lowrank_model.norm.weight)
        template_dense.norm.bias.copy_(lowrank_model.norm.bias)
        template_dense.head.weight.copy_(lowrank_model.head.weight)
        for b_dst, b_src in zip(template_dense.layers, lowrank_model.layers):
            b_dst.l1.weight.copy_(b_src.l1.weight)
            b_dst.l1.bias.copy_(b_src.l1.bias)
            b_dst.l2.weight.copy_(b_src.l2.weight)
            b_dst.l2.bias.copy_(b_src.l2.bias)
            for attr in ("inp", "out", "up", "down"):
                m_src = getattr(b_src, attr)
                w_eff = m_src.effective_weight() if isinstance(m_src, LowRankDeltaLinear) else m_src.weight
                getattr(b_dst, attr).weight.copy_(w_eff)
    return template_dense


@torch.no_grad()
def panel_nll_bits(model: nn.Module, eval_x: torch.Tensor, eval_y: torch.Tensor, batch_size: int = 512) -> float:
    """Total cross-entropy of (eval_x, eval_y) in bits."""
    total_nats = 0.0
    dev_type = next(model.parameters()).device.type
    for xb, yb in zip(eval_x.split(batch_size), eval_y.split(batch_size)):
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            if yb.dim() == 1:
                logits = model(xb).float()
                total_nats += float(F.cross_entropy(logits, yb, reduction="sum").item())
            else:
                # Multi-token autoregressive target at the end of sequence
                k = yb.size(1)
                h = model.forward_seq(xb)[:, -k:].float()
                logits = model.head(h)
                total_nats += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum").item())
    return total_nats / math.log(2.0)


@torch.no_grad()
def compute_pac_bayes_mdl_bits(
    model: nn.Module,
    theta0_state: dict[str, torch.Tensor],
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    sigmas: tuple[float, ...] = (0.0015, 0.003, 0.006, 0.010, 0.016, 0.025),
    mc_draws: int = 3,
    seed: int = 20261223,
) -> dict:
    """Hinton-van Camp / PAC-Bayes Gaussian channel two-part MDL bound in bits."""
    saved = {k: p.detach().clone() for k, p in model.named_parameters()}
    sq_norm = 0.0
    p_count = 0
    for k, p in saved.items():
        diff = (p.float() - theta0_state[k].to(p.device).float())
        sq_norm += float(diff.pow(2).sum().item())
        p_count += p.numel()

    clean_data_bits = panel_nll_bits(model, eval_x, eval_y)
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    best_total = float("inf")
    best_rec = None
    grid = {}

    for sigma in sigmas:
        s2 = sigma * sigma
        # Optimal empirical Gaussian prior variance tau0^2 = (||dtheta||^2 / P) + sigma^2
        # gives exact Gaussian channel KL = (P / (2 ln 2)) * ln(1 + ||dtheta||^2 / (P * sigma^2)) + 32 bits for scalar tau0
        snr = sq_norm / max(p_count * s2, 1e-18)
        kl_bits = (p_count / (2.0 * math.log(2.0))) * math.log1p(snr) + 32.0

        noisy_bits_acc = 0.0
        for _ in range(mc_draws):
            for k, p in model.named_parameters():
                noise = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen) * sigma
                p.data.copy_(saved[k] + noise)
            noisy_bits_acc += panel_nll_bits(model, eval_x, eval_y)
        for k, p in model.named_parameters():
            p.data.copy_(saved[k])

        data_bits = noisy_bits_acc / mc_draws
        tot = kl_bits + data_bits
        rec = dict(sigma=sigma, weight_kl_bits=kl_bits, noisy_data_bits=data_bits, total_pac_bits=tot)
        grid[f"{sigma:.4f}"] = rec
        if tot < best_total:
            best_total = tot
            best_rec = rec

    return dict(
        delta_l2_norm=math.sqrt(sq_norm),
        param_count=p_count,
        clean_data_bits=clean_data_bits,
        best_sigma=best_rec["sigma"],
        weight_kl_bits=best_rec["weight_kl_bits"],
        noisy_data_bits=best_rec["noisy_data_bits"],
        total_pac_bits=best_rec["total_pac_bits"],
        grid=grid,
    )


@torch.no_grad()
def compute_twopart_zlib_bits(
    model: nn.Module,
    theta0_state: dict[str, torch.Tensor],
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    bit_widths: tuple[int, ...] = (2, 3, 4, 6, 8),
) -> dict:
    """Actual physical two-part code in bits: zlib-compressed uniform quantized delta-weights + residual data NLL bits."""
    saved = {k: p.detach().clone() for k, p in model.named_parameters()}
    best_total = float("inf")
    best_rec = None
    by_bits = {}

    for b in bit_widths:
        qmax = (1 << (b - 1)) - 1
        chunks = []
        for k, p in sorted(saved.items()):
            d = (p.float() - theta0_state[k].to(p.device).float())
            mx = float(d.abs().max().item())
            scale = mx / max(qmax, 1) if mx > 0 else 0.0
            if scale > 0:
                q = torch.clamp(torch.round(d / scale), -qmax, qmax).to(torch.int8)
                q_hat = q.float() * scale
            else:
                q = torch.zeros_like(d, dtype=torch.int8)
                q_hat = torch.zeros_like(d)
            # Reconstruct quantized model weight
            dict(model.named_parameters())[k].data.copy_((theta0_state[k].to(p.device).float() + q_hat).to(p.dtype))
            chunks.append(struct.pack("<f", scale))
            chunks.append(q.cpu().contiguous().numpy().tobytes())

        compressed = zlib.compress(b"".join(chunks), level=9)
        payload_bits = len(compressed) * 8.0
        res_data_bits = panel_nll_bits(model, eval_x, eval_y)
        tot = payload_bits + res_data_bits
        rec = dict(bits=b, payload_bytes=len(compressed), payload_bits=payload_bits,
                   residual_data_bits=res_data_bits, total_twopart_bits=tot)
        by_bits[str(b)] = rec
        if tot < best_total:
            best_total = tot
            best_rec = rec

    for k, p in model.named_parameters():
        p.data.copy_(saved[k])

    return dict(
        best_quant_bits=best_rec["bits"],
        payload_bits=best_rec["payload_bits"],
        residual_data_bits=best_rec["residual_data_bits"],
        total_twopart_bits=best_rec["total_twopart_bits"],
        by_bits=by_bits,
    )
