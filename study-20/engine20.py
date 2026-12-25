"""Core 8-Billion-parameter scratch architectures & FP32-Master 2-GPU NVLink engine for Series P20 (kross-cdt20-20261224):
1. DenseGPT20: causal dense transformers from 10.83M up to 8.056B (40x4096 = 8,055,889,920 params) with balanced 2-GPU NVLink stage placement,
   2-microbatch overlapped execution, and layerwise gradient checkpointing.
2. SparseMoEGPT20: 8.093B ultra-sparse 128-expert MoE transformer (16x1536, 128 routed experts top-4 + 1 shared expert = 8,092,683,264 params,
   2,048 routed experts total, 3.125% routed sparsity, 489.9M active/token) with balanced 2-GPU NVLink placement (8+8 layers),
   zero-drop vectorized StridedBatchedGemm (torch.bmm) dispatch, multi-polar 2,048-expert census, and Targeted Forced-Routing Alignment.
3. FP32MasterAdamW: chunked IEEE-754 FP32 master-weight + FP32-moment fused CUDA AdamW with exact cross-GPU FP32 global L2 gradient clipping."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DENSE_PROFILES = {
    "small":   (384,  6),   #    10,829,568 params (10.83M)
    "medium":  (768,  12),  #    85,378,560 params (85.38M)
    "big":     (2048, 20),  # 1,007,882,240 params (1.008B)
    "xlarge":  (3072, 36),  # 4,078,934,016 params (4.079B)
    "xxlarge": (4096, 40),  # 8,055,889,920 params (8.056B from scratch!)
}


def setup_deterministic_cuda():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sync_and_empty_cache():
    """Synchronize ALL visible CUDA devices before releasing caching-allocator / expandable-segment blocks."""
    if torch.cuda.is_available():
        for gi in range(torch.cuda.device_count()):
            torch.cuda.synchronize(gi)
        torch.cuda.empty_cache()
        for gi in range(torch.cuda.device_count()):
            torch.cuda.synchronize(gi)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_exclusive_gpus():
    """Verify every GPU in CUDA_VISIBLE_DEVICES is exclusively owned by our PID with <=64 MiB foreign usage."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis != "", "CUDA_VISIBLE_DEVICES must be explicitly set"
    gpu_ids = [g.strip() for g in vis.split(",") if g.strip()]
    assert 1 <= len(gpu_ids) <= 4, f"Expected 1..4 visible GPUs, got {gpu_ids}"
    my_pid = str(os.getpid())
    uuids = []
    for gid in gpu_ids:
        info = subprocess.check_output(
            ["nvidia-smi", "-i", gid, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        uuid_s, mem_s = [x.strip() for x in info.split(",")]
        apps = subprocess.check_output(
            ["nvidia-smi", "-i", gid, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).splitlines()
        foreign = [p.strip() for p in apps if p.strip() and p.strip() != my_pid]
        if foreign or int(mem_s) > 64:
            raise RuntimeError(f"GPU {gid} ({uuid_s}) not exclusive: foreign_pids={foreign}, mem_MiB={mem_s}")
        uuids.append((gid, uuid_s))
    return uuids


class _MasterChunk:
    def __init__(self, dev: torch.device, base_lr: float, wd: float, bf16_params: list[nn.Parameter]):
        self.dev = dev
        self.base_lr = base_lr
        self.wd = wd
        self.bf16_params = bf16_params
        self.total_elems = sum(p.numel() for p in bf16_params)
        self.masters = [p.detach().to(device=dev, dtype=torch.float32).clone().requires_grad_(True) for p in bf16_params]
        self.opt = torch.optim.AdamW(self.masters, lr=base_lr, weight_decay=wd, fused=(dev.type == "cuda"))


class FP32MasterAdamW:
    """Exact IEEE-754 FP32 master-weight + FP32-moment fused AdamW across 1 or 2 GPUs using a single pre-allocated
    reusable FP32 grad scratch buffer per device and fused _foreach multi-tensor kernels (zero CPU-GPU syncs, zero per-step mallocs)."""
    def __init__(self, params_or_groups, lr: float = 1e-4, weight_decay: float = 0.01, chunk_elems: int = 700_000_000):
        params_or_groups = list(params_or_groups)
        if not params_or_groups:
            raise ValueError("Empty parameter list for FP32MasterAdamW")
        if isinstance(params_or_groups[0], dict):
            raw_groups = params_or_groups
        else:
            raw_groups = [{"params": params_or_groups, "lr": lr, "weight_decay": weight_decay}]

        self.chunks: list[_MasterChunk] = []
        self.primary_dev: torch.device | None = None
        max_elems_by_dev: dict[torch.device, int] = {}
        for g in raw_groups:
            g_lr = float(g.get("lr", lr))
            g_wd = float(g.get("weight_decay", weight_decay))
            by_dev: dict[torch.device, list[nn.Parameter]] = {}
            for p in g["params"]:
                if p.requires_grad:
                    by_dev.setdefault(p.device, []).append(p)
                    if self.primary_dev is None:
                        self.primary_dev = p.device
            for dev, plist in by_dev.items():
                cur_list: list[nn.Parameter] = []
                cur_n = 0
                for p in plist:
                    if cur_list and (cur_n + p.numel() > chunk_elems):
                        ch = _MasterChunk(dev, g_lr, g_wd, cur_list)
                        self.chunks.append(ch)
                        max_elems_by_dev[dev] = max(max_elems_by_dev.get(dev, 0), ch.total_elems)
                        cur_list = []
                        cur_n = 0
                    cur_list.append(p)
                    cur_n += p.numel()
                if cur_list:
                    ch = _MasterChunk(dev, g_lr, g_wd, cur_list)
                    self.chunks.append(ch)
                    max_elems_by_dev[dev] = max(max_elems_by_dev.get(dev, 0), ch.total_elems)
        assert self.primary_dev is not None, "No trainable parameters in FP32MasterAdamW"
        self._scratch_fp32 = {
            dev: torch.empty(n_el, device=dev, dtype=torch.float32)
            for dev, n_el in max_elems_by_dev.items()
        }

    def set_lr_scale(self, scale: float):
        for ch in self.chunks:
            new_lr = ch.base_lr * scale
            for pg in ch.opt.param_groups:
                pg["lr"] = new_lr

    def set_lr(self, new_lr: float):
        for ch in self.chunks:
            for pg in ch.opt.param_groups:
                pg["lr"] = new_lr

    def zero_grad(self):
        for ch in self.chunks:
            for p in ch.bf16_params:
                p.grad = None

    def reset_state_from_bf16(self):
        """Synchronize FP32 master weights from freshly restored BF16 model weights and reset AdamW moments/step in-place (zero allocations)."""
        for ch in self.chunks:
            with torch.cuda.device(ch.dev):
                with torch.no_grad():
                    for p in ch.bf16_params:
                        p.grad = None
                    torch._foreach_copy_(ch.masters, ch.bf16_params)
                    for m in ch.masters:
                        m.grad = None
                        st = ch.opt.state.get(m)
                        if st:
                            if "exp_avg" in st:
                                st["exp_avg"].zero_()
                            if "exp_avg_sq" in st:
                                st["exp_avg_sq"].zero_()
                            if "step" in st:
                                if isinstance(st["step"], torch.Tensor):
                                    st["step"].zero_()
                                else:
                                    st["step"] = 0
                for pg in ch.opt.param_groups:
                    pg["lr"] = ch.base_lr

    def step(self, max_grad_norm: float | None = 1.0):
        assert self.primary_dev is not None
        # Single-pass exact global FP32 L2 gradient norm directly from BF16 grads under explicit device contexts
        sq_sum = torch.zeros((), device=self.primary_dev, dtype=torch.float32)
        for ch in self.chunks:
            with torch.cuda.device(ch.dev):
                grads = [p.grad for p in ch.bf16_params if p.grad is not None]
                if not grads:
                    continue
                dev_sq = torch.stack([torch.linalg.vector_norm(g, 2.0, dtype=torch.float32) for g in grads]).pow(2).sum()
            sq_sum = sq_sum + dev_sq.to(self.primary_dev)

        clip_coef = torch.clamp(max_grad_norm / (sq_sum.sqrt() + 1e-6), max=1.0) if max_grad_norm is not None else None

        for ch in self.chunks:
            c_dev = clip_coef.to(ch.dev) if clip_coef is not None else None
            with torch.cuda.device(ch.dev):
                active_pairs = [(p, m) for p, m in zip(ch.bf16_params, ch.masters) if p.grad is not None]
                if not active_pairs:
                    continue
                scratch = self._scratch_fp32[ch.dev]
                g_bf16 = [p.grad for p, _ in active_pairs]
                m_act = [m for _, m in active_pairs]
                p_act = [p for p, _ in active_pairs]
                views = []
                off = 0
                for g in g_bf16:
                    n = g.numel()
                    views.append(scratch[off:off + n].view_as(g))
                    off += n
                torch._foreach_copy_(views, g_bf16)
                for p in p_act:
                    p.grad = None
                if c_dev is not None:
                    torch._foreach_mul_(views, c_dev)
                for m_fp32, v32 in zip(m_act, views):
                    m_fp32.grad = v32
                ch.opt.step()
                for m_fp32 in m_act:
                    m_fp32.grad = None
                with torch.no_grad():
                    torch._foreach_copy_(p_act, m_act)


class DenseBlock20(nn.Module):
    def __init__(self, w: int, layers: int):
        super().__init__()
        self.heads = w // 64
        self.l1 = nn.LayerNorm(w)
        self.l2 = nn.LayerNorm(w)
        self.inp = nn.Linear(w, w * 3, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.up = nn.Linear(w, 4 * w, bias=False)
        self.down = nn.Linear(4 * w, w, bias=False)
        scale = (2 * layers) ** -0.5
        with torch.no_grad():
            nn.init.normal_(self.inp.weight, std=0.02)
            nn.init.normal_(self.out.weight, std=0.02 * scale)
            nn.init.normal_(self.up.weight, std=0.02)
            nn.init.normal_(self.down.weight, std=0.02 * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        q, k, v = self.inp(self.l1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = x + self.out(a.transpose(1, 2).reshape(b, t, w))
        return y + self.down(F.gelu(self.up(self.l2(y)), approximate="tanh"))


class DenseGPT20(nn.Module):
    """Causal dense transformer up to 8.056B (40x4096 = 8,055,889,920 params) with direct 2-GPU NVLink stage allocation."""
    def __init__(self, w: int, n: int, vocab_size: int = 256, max_len: int = 16,
                 use_checkpoint: bool = False, dev0: torch.device | str = "cpu", dev1: torch.device | str | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.width = w
        self.depth = n
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.use_checkpoint = use_checkpoint
        self.dev0 = torch.device(dev0)
        self.dev1 = torch.device(dev1) if dev1 is not None else self.dev0
        self.split_idx = n // 2

        orig_dtype = torch.get_default_dtype()
        try:
            if dtype is not None:
                torch.set_default_dtype(dtype)
            with torch.device(self.dev0):
                self.word = nn.Embedding(vocab_size, w)
                self.position = nn.Parameter(torch.randn(max_len, w) * 0.02)
                nn.init.normal_(self.word.weight, std=0.02)
                stage0_layers = [DenseBlock20(w, n) for _ in range(self.split_idx)]
            with torch.device(self.dev1):
                stage1_layers = [DenseBlock20(w, n) for _ in range(self.split_idx, n)]
                self.norm = nn.LayerNorm(w)
                self.head = nn.Linear(w, vocab_size, bias=False)
                nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))
            self.layers = nn.ModuleList(stage0_layers + stage1_layers)
        finally:
            torch.set_default_dtype(orig_dtype)

    def forward_stage0(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.dev0:
            x = x.to(self.dev0, non_blocking=True)
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        for li in range(self.split_idx):
            blk = self.layers[li]
            h = checkpoint(blk, h, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(h)
        return h

    def forward_stage1(self, h: torch.Tensor) -> torch.Tensor:
        if h.device != self.dev1:
            h = h.to(self.dev1, non_blocking=True)
        for li in range(self.split_idx, self.depth):
            blk = self.layers[li]
            h = checkpoint(blk, h, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(h)
        return self.head(self.norm(h)[:, -1])

    def forward_seq(self, x: torch.Tensor, capture_all_layers: bool = False, capture_pos: int = -1):
        if x.device != self.dev0:
            x = x.to(self.dev0, non_blocking=True)
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        states = [h[:, capture_pos].detach().float().to(self.dev0)] if capture_all_layers else None
        for li, layer in enumerate(self.layers):
            if li == self.split_idx and h.device != self.dev1:
                h = h.to(self.dev1, non_blocking=True)
            if self.use_checkpoint and self.training and not capture_all_layers:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
            if capture_all_layers:
                states.append(h[:, capture_pos].detach().float().to(self.dev0))
        h_norm = self.norm(h)
        if capture_all_layers:
            return h_norm, states
        return h_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_seq(x)[:, -1])

    def forward_2mb_ce(self, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        """4-microbatch overlapped GPipe forward across dev0 and dev1 (20% bubble instead of 33%); mathematically identical to full-batch CE."""
        if self.dev0 == self.dev1 or xb.size(0) < 8 or (xb.size(0) % 4 != 0):
            logits = self.forward(xb)
            return F.cross_entropy(logits, yb.to(logits.device))
        xs = xb.chunk(4, dim=0)
        ys = yb.chunk(4, dim=0)
        h0 = self.forward_stage0(xs[0]).to(self.dev1, non_blocking=True)
        h1 = self.forward_stage0(xs[1])
        o0 = self.forward_stage1(h0)
        h1 = h1.to(self.dev1, non_blocking=True)
        h2 = self.forward_stage0(xs[2])
        o1 = self.forward_stage1(h1)
        h2 = h2.to(self.dev1, non_blocking=True)
        h3 = self.forward_stage0(xs[3])
        o2 = self.forward_stage1(h2)
        h3 = h3.to(self.dev1, non_blocking=True)
        o3 = self.forward_stage1(h3)
        return 0.25 * (
            F.cross_entropy(o0, ys[0].to(self.dev1))
            + F.cross_entropy(o1, ys[1].to(self.dev1))
            + F.cross_entropy(o2, ys[2].to(self.dev1))
            + F.cross_entropy(o3, ys[3].to(self.dev1))
        )


class BatchedSparseMoE128(nn.Module):
    """Zero-drop vectorized 128-expert top-4 + 1 shared expert MoE layer (3.125% routed sparsity) using 2 cuBLAS torch.bmm calls."""
    def __init__(self, w: int = 1536, layers: int = 16, n_experts: int = 128, top_k: int = 4, expert_dim: int = 1248):
        super().__init__()
        self.w = w
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_dim = expert_dim

        self.gate = nn.Linear(w, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)

        self.shared_up = nn.Linear(w, expert_dim, bias=False)
        self.shared_down = nn.Linear(expert_dim, w, bias=False)

        std_in = 0.02
        scale = (2 * layers) ** -0.5
        self.routed_up = nn.Parameter(torch.randn(n_experts, w, expert_dim) * std_in)
        self.routed_down = nn.Parameter(torch.randn(n_experts, expert_dim, w) * (std_in * scale))

        with torch.no_grad():
            nn.init.normal_(self.shared_up.weight, std=std_in)
            nn.init.normal_(self.shared_down.weight, std=std_in * scale)

        self.forced_experts: list[int] | None = None
        self.allowed_experts_mask: torch.Tensor | None = None  # optional [128] float bias mask
        self.last_aux_loss: torch.Tensor | None = None

    def forward_reference_naive(self, x: torch.Tensor) -> torch.Tensor:
        """Exact loop reference used ONLY in --self-test to prove mathematical equivalence at 128 experts."""
        orig_shape = x.shape
        xf = x.reshape(-1, self.w)
        sh = self.shared_down(F.gelu(self.shared_up(xf), approximate="tanh"))
        logits = self.gate(xf).float()
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, self.top_k, dim=-1)
        top_p = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)
        routed = torch.zeros_like(xf)
        for slot in range(self.top_k):
            idx_s = top_i[:, slot]
            w_s = top_p[:, slot].unsqueeze(-1)
            for e in range(self.n_experts):
                m = (idx_s == e)
                if m.any():
                    xe = xf[m]
                    he = F.gelu(xe @ self.routed_up[e], approximate="tanh")
                    routed[m] = routed[m] + w_s[m] * (he @ self.routed_down[e])
        return (sh + routed).reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.reshape(-1, self.w)
        n_tok = xf.size(0)

        sh = self.shared_down(F.gelu(self.shared_up(xf), approximate="tanh"))

        logits = self.gate(xf).float()
        if self.allowed_experts_mask is not None:
            logits = logits + self.allowed_experts_mask.to(logits.device)
        probs = F.softmax(logits, dim=-1)

        if self.forced_experts:
            f_ids = self.forced_experts[:self.top_k]
            rem_k = self.top_k - len(f_ids)
            if rem_k > 0:
                masked_probs = probs.clone()
                masked_probs[:, f_ids] = -1.0
                _, rem_idx = torch.topk(masked_probs, rem_k, dim=-1)
                f_tensor = torch.tensor(f_ids, device=xf.device, dtype=torch.long).unsqueeze(0).expand(n_tok, -1)
                top_i = torch.cat([f_tensor, rem_idx], dim=-1)
            else:
                top_i = torch.tensor(f_ids, device=xf.device, dtype=torch.long).unsqueeze(0).expand(n_tok, -1)
            top_p = torch.gather(probs, 1, top_i)
            min_w = 0.5 / self.top_k
            top_p = torch.clamp(top_p, min=min_w)
        else:
            top_p, top_i = torch.topk(probs, self.top_k, dim=-1)

        top_p = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(xf.dtype)

        # Switch load-balancing loss across all 128 experts
        flat_e = top_i.reshape(-1)
        counts = torch.bincount(flat_e, minlength=self.n_experts)
        frac_routed = counts.float() / max(n_tok * self.top_k, 1)
        mean_prob = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * torch.sum(frac_routed * mean_prob)

        routed = xf.new_zeros((n_tok, self.w))
        flat_tok = torch.arange(n_tok, device=xf.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
        flat_w = top_p.reshape(-1).unsqueeze(-1)

        # Hybrid heavy/light zero-drop dispatch: prevents [128, 8192, w] 3.2GB zero-padding spikes when a few experts are hot!
        avg_load = max((n_tok * self.top_k) // self.n_experts, 16)
        heavy_cap = max(512, 3 * avg_load)
        max_c_all = int(counts.max().item())

        if max_c_all <= heavy_cap:
            max_c = max(max_c_all, 1)
            perm = torch.argsort(flat_e)
            e_sorted = flat_e[perm]
            offsets = torch.cumsum(counts, dim=0) - counts
            rank_in_e = torch.arange(flat_e.numel(), device=xf.device) - offsets[e_sorted]
            tok_sorted = flat_tok[perm]

            buf_in = xf.new_zeros((self.n_experts, max_c, self.w))
            buf_in[e_sorted, rank_in_e] = xf[tok_sorted]
            hid = F.gelu(torch.bmm(buf_in, self.routed_up), approximate="tanh")
            buf_out = torch.bmm(hid, self.routed_down)
            gathered = buf_out[e_sorted, rank_in_e] * flat_w[perm]
            routed.index_add_(0, tok_sorted, gathered.to(xf.dtype))
        else:
            heavy_mask_e = counts > heavy_cap
            heavy_ids = torch.nonzero(heavy_mask_e, as_tuple=False).squeeze(-1).tolist()
            if isinstance(heavy_ids, int):
                heavy_ids = [heavy_ids]
            # 1) Dense packed 2D GEMMs for the few hot/forced experts (zero padding!)
            for he in heavy_ids:
                m_h = (flat_e == he)
                t_h = flat_tok[m_h]
                w_h = flat_w[m_h]
                xh = xf[t_h]
                hh = F.gelu(xh @ self.routed_up[he], approximate="tanh")
                yh = (hh @ self.routed_down[he]) * w_h
                routed.index_add_(0, t_h, yh.to(xf.dtype))

            # 2) Single StridedBatchedGemm across all remaining light experts (max_c <= heavy_cap -> <200 MB!)
            light_mask_flat = ~heavy_mask_e[flat_e]
            if light_mask_flat.any():
                fe_l = flat_e[light_mask_flat]
                ft_l = flat_tok[light_mask_flat]
                fw_l = flat_w[light_mask_flat]
                counts_l = counts.clone()
                counts_l[heavy_mask_e] = 0
                max_cl = max(int(counts_l.max().item()), 1)

                perm_l = torch.argsort(fe_l)
                es_l = fe_l[perm_l]
                offs_l = torch.cumsum(counts_l, dim=0) - counts_l
                rank_l = torch.arange(fe_l.numel(), device=xf.device) - offs_l[es_l]
                ts_l = ft_l[perm_l]

                buf_in = xf.new_zeros((self.n_experts, max_cl, self.w))
                buf_in[es_l, rank_l] = xf[ts_l]
                hid = F.gelu(torch.bmm(buf_in, self.routed_up), approximate="tanh")
                buf_out = torch.bmm(hid, self.routed_down)
                gathered_l = buf_out[es_l, rank_l] * fw_l[perm_l]
                routed.index_add_(0, ts_l, gathered_l.to(xf.dtype))

        return (sh + routed).reshape(orig_shape)

    @torch.no_grad()
    def census_128_outputs(self, h_normed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate ALL 128 experts simultaneously on h_normed [B, w], returning (expert_out [128, B, w], shared_out [B, w])."""
        b = h_normed.size(0)
        hx = h_normed.unsqueeze(0).expand(self.n_experts, b, self.w).contiguous()
        hid = F.gelu(torch.bmm(hx, self.routed_up), approximate="tanh")
        out = torch.bmm(hid, self.routed_down)
        sh_out = self.shared_down(F.gelu(self.shared_up(h_normed), approximate="tanh"))
        return out, sh_out


class MoEBlock20(nn.Module):
    def __init__(self, w: int = 1536, layers: int = 16, n_experts: int = 128, top_k: int = 4, expert_dim: int = 1248):
        super().__init__()
        self.heads = w // 64
        self.l1 = nn.LayerNorm(w)
        self.l2 = nn.LayerNorm(w)
        self.inp = nn.Linear(w, w * 3, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.moe = BatchedSparseMoE128(w=w, layers=layers, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
        scale = (2 * layers) ** -0.5
        with torch.no_grad():
            nn.init.normal_(self.inp.weight, std=0.02)
            nn.init.normal_(self.out.weight, std=0.02 * scale)

    def attn_forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        q, k, v = self.inp(self.l1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(a.transpose(1, 2).reshape(b, t, w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.attn_forward(x)
        return y + self.moe(self.l2(y))


class SparseMoEGPT20(nn.Module):
    """8,092,683,264-parameter (8.093B) 16-layer 128-expert top-4 + 1 shared expert (2,048 routed experts) causal LM from scratch
    with balanced 2-GPU NVLink stage placement (8+8 layers)."""
    def __init__(self, w: int = 1536, n: int = 16, vocab_size: int = 8192, max_len: int = 128,
                 n_experts: int = 128, top_k: int = 4, expert_dim: int = 1248, use_checkpoint: bool = True,
                 dev0: torch.device | str = "cpu", dev1: torch.device | str | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.width = w
        self.depth = n
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.use_checkpoint = use_checkpoint
        self.dev0 = torch.device(dev0)
        self.dev1 = torch.device(dev1) if dev1 is not None else self.dev0
        self.split_idx = n // 2

        orig_dtype = torch.get_default_dtype()
        try:
            if dtype is not None:
                torch.set_default_dtype(dtype)
            with torch.device(self.dev0):
                self.word = nn.Embedding(vocab_size, w)
                self.position = nn.Parameter(torch.randn(max_len, w) * 0.02)
                nn.init.normal_(self.word.weight, std=0.02)
                s0 = [MoEBlock20(w=w, layers=n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
                      for _ in range(self.split_idx)]
            with torch.device(self.dev1):
                s1 = [MoEBlock20(w=w, layers=n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
                      for _ in range(self.split_idx, n)]
                self.norm = nn.LayerNorm(w)
                self.head = nn.Linear(w, vocab_size, bias=False)
                nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))
            self.layers = nn.ModuleList(s0 + s1)
        finally:
            torch.set_default_dtype(orig_dtype)

    def total_aux_loss(self) -> torch.Tensor:
        vals = [blk.moe.last_aux_loss.to(self.dev1) for blk in self.layers if blk.moe.last_aux_loss is not None]
        if not vals:
            return torch.tensor(0.0, device=self.dev1)
        return torch.stack(vals).mean()

    def forward_stage0(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.dev0:
            x = x.to(self.dev0, non_blocking=True)
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        for li in range(self.split_idx):
            blk = self.layers[li]
            h = checkpoint(blk, h, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(h)
        return h

    def forward_stage1(self, h: torch.Tensor) -> torch.Tensor:
        if h.device != self.dev1:
            h = h.to(self.dev1, non_blocking=True)
        for li in range(self.split_idx, self.depth):
            blk = self.layers[li]
            h = checkpoint(blk, h, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(h)
        return self.head(self.norm(h))

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_stage0(x)
        if h.device != self.dev1:
            h = h.to(self.dev1, non_blocking=True)
        for li in range(self.split_idx, self.depth):
            blk = self.layers[li]
            h = checkpoint(blk, h, use_reentrant=False) if (self.use_checkpoint and self.training) else blk(h)
        return self.norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_hidden(x))

    def forward_2mb_pretrain(self, docs: torch.Tensor, aux_coef: float = 0.01) -> tuple[torch.Tensor, float]:
        """2-microbatch overlapped LM step across dev0 & dev1 (optimal for batched MoE dispatch), returning (total_loss_on_dev1, ce_scalar)."""
        inp = docs[:, :-1]
        tgt = docs[:, 1:]
        if self.dev0 == self.dev1 or docs.size(0) < 4 or (docs.size(0) % 2 != 0):
            lg = self.forward(inp)
            ce = F.cross_entropy(lg.reshape(-1, self.vocab_size), tgt.to(self.dev1).reshape(-1))
            return ce + aux_coef * self.total_aux_loss(), float(ce.item())
        x0, x1 = inp.chunk(2, dim=0)
        y0, y1 = tgt.chunk(2, dim=0)
        h0 = self.forward_stage0(x0).to(self.dev1, non_blocking=True)
        h1 = self.forward_stage0(x1)
        lg0 = self.forward_stage1(h0)
        aux0 = self.total_aux_loss()
        h1 = h1.to(self.dev1, non_blocking=True)
        lg1 = self.forward_stage1(h1)
        aux1 = self.total_aux_loss()
        ce = 0.5 * (
            F.cross_entropy(lg0.reshape(-1, self.vocab_size), y0.to(self.dev1).reshape(-1))
            + F.cross_entropy(lg1.reshape(-1, self.vocab_size), y1.to(self.dev1).reshape(-1))
        )
        loss = ce + aux_coef * 0.5 * (aux0 + aux1)
        return loss, float(ce.item())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def run_self_test():
    setup_deterministic_cuda()
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev0 = torch.device("cuda:0" if n_gpu >= 1 else "cpu")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else dev0)
    print(f"=== engine20 self-test on dev0={dev0}, dev1={dev1} (n_gpu={n_gpu}) ===", flush=True)

    # 1. Verify BatchedSparseMoE128 equivalence against naive loop reference
    torch.manual_seed(20261224)
    moe_test = BatchedSparseMoE128(w=128, layers=4, n_experts=128, top_k=4, expert_dim=96).to(dev0)
    xt = torch.randn(8, 16, 128, device=dev0)
    y_fast = moe_test(xt)
    y_ref = moe_test.forward_reference_naive(xt)
    max_diff_fp32 = float((y_fast - y_ref).abs().max().item())
    print(f"BatchedSparseMoE128 vs naive FP32 max_diff = {max_diff_fp32:.3e}", flush=True)
    assert max_diff_fp32 < 1e-5, f"MoE-128 dispatch mismatch: {max_diff_fp32}"
    del moe_test, xt, y_fast, y_ref

    # 2. Verify 2-microbatch CE mathematical equivalence & FP32MasterAdamW.reset_state_from_bf16() bit-exactness
    torch.manual_seed(2026)
    m_small = DenseGPT20(128, 4, vocab_size=64, max_len=16, use_checkpoint=True, dev0=dev0, dev1=dev1, dtype=torch.bfloat16)
    snap0 = {k: v.detach().cpu().clone() for k, v in m_small.state_dict().items()}
    xs = torch.randint(0, 64, (16, 16), device=dev0)
    ys = torch.randint(0, 64, (16,), device=dev0)
    l_full = F.cross_entropy(m_small(xs).float(), ys.to(dev1))
    l_2mb = m_small.forward_2mb_ce(xs, ys).float()
    diff_2mb = float((l_full - l_2mb).abs().item())
    print(f"2-microbatch pipeline vs full-batch CE diff = {diff_2mb:.3e}", flush=True)
    assert diff_2mb < 2e-2

    opt_ref = FP32MasterAdamW(m_small.parameters(), lr=3e-4, weight_decay=0.0)
    for _ in range(3):
        opt_ref.zero_grad()
        m_small.forward_2mb_ce(xs, ys).backward()
        opt_ref.step(max_grad_norm=1.0)
    out_first = m_small(xs).detach().float().clone()

    with torch.no_grad():
        for k, p in m_small.state_dict().items():
            p.copy_(snap0[k])
    opt_ref.reset_state_from_bf16()
    for _ in range(3):
        opt_ref.zero_grad()
        m_small.forward_2mb_ce(xs, ys).backward()
        opt_ref.step(max_grad_norm=1.0)
    out_reset = m_small(xs).detach().float().clone()
    reset_diff = float((out_first - out_reset).abs().max().item())
    print(f"FP32MasterAdamW.reset_state_from_bf16 bit-exact diff = {reset_diff:.3e}", flush=True)
    assert reset_diff == 0.0, f"Expected exact 0.0 after reset_state_from_bf16, got {reset_diff}"
    del m_small, opt_ref, snap0, xs, ys, l_full, l_2mb, out_first, out_reset

    # 3. Verify exact parameter counts on meta device
    dense_counts = {}
    for name, (w, n) in DENSE_PROFILES.items():
        m = DenseGPT20(w, n, vocab_size=256, max_len=16, dev0="meta", dev1="meta")
        dense_counts[name] = count_params(m)
    print("DenseGPT20 parameter counts:", dense_counts, flush=True)
    assert dense_counts["xlarge"] == 4078934016
    assert dense_counts["xxlarge"] == 8055889920

    m_moe = SparseMoEGPT20(dev0="meta", dev1="meta")
    moe_total = count_params(m_moe)
    gate_total = sum(p.numel() for k, p in m_moe.named_parameters() if ".gate." in k)
    print(f"SparseMoEGPT20 total params = {moe_total:,} (2,048 routed experts) | router gate params = {gate_total:,} ({gate_total/moe_total*100:.4f}%)", flush=True)
    assert moe_total == 8092683264 and gate_total == 3145728

    if n_gpu >= 2:
        # 4. Benchmark 8.056B DenseGPT20 (40x4096) with FP32MasterAdamW across 2xH100
        torch.cuda.empty_cache()
        for gi in (0, 1):
            torch.cuda.reset_peak_memory_stats(gi)
        m8d = DenseGPT20(4096, 40, vocab_size=256, max_len=16, use_checkpoint=True, dev0=dev0, dev1=dev1, dtype=torch.bfloat16)
        opt_d = FP32MasterAdamW(m8d.parameters(), lr=8e-5, weight_decay=0.01)
        xb = torch.randint(0, 256, (512, 16), device=dev0)
        yb = torch.randint(0, 256, (512,), device=dev0)
        for step in range(4):
            if step == 1:
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)
                t0 = time.monotonic()
            opt_d.zero_grad()
            loss = m8d.forward_2mb_ce(xb, yb)
            loss.backward()
            opt_d.step(max_grad_norm=1.0)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        dt_d = (time.monotonic() - t0) / 3.0
        p0 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        p1 = torch.cuda.max_memory_allocated(1) / (1024 ** 3)
        print(f"[8.056B DenseGPT20 FP32-Master] step_time={dt_d*1000:.1f}ms ({512*16/dt_d:,.0f} tok/s) | peak_VRAM=({p0:.2f}, {p1:.2f}) GiB", flush=True)
        del m8d, opt_d, xb, yb
        torch.cuda.empty_cache()

        # 5. Benchmark 8.093B 128-Expert SparseMoEGPT20 (2,048 experts) with FP32MasterAdamW across 2xH100
        for gi in (0, 1):
            torch.cuda.reset_peak_memory_stats(gi)
        m8m = SparseMoEGPT20(use_checkpoint=True, dev0=dev0, dev1=dev1, dtype=torch.bfloat16)
        opt_m = FP32MasterAdamW(m8m.parameters(), lr=2.5e-4, weight_decay=0.01)
        xm = torch.randint(0, 8192, (128, 128), device=dev0)
        for step in range(4):
            if step == 1:
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)
                t0 = time.monotonic()
            opt_m.zero_grad()
            loss, _ = m8m.forward_2mb_pretrain(xm, aux_coef=0.01)
            loss.backward()
            opt_m.step(max_grad_norm=1.0)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        dt_m = (time.monotonic() - t0) / 3.0
        p0 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        p1 = torch.cuda.max_memory_allocated(1) / (1024 ** 3)
        print(f"[8.093B 128-Expert MoE FP32-Master] step_time={dt_m*1000:.1f}ms ({128*128/dt_m:,.0f} tok/s) | peak_VRAM=({p0:.2f}, {p1:.2f}) GiB", flush=True)
        del m8m, opt_m, xm
        torch.cuda.empty_cache()

    print("=== engine20 self-test PASSED ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
