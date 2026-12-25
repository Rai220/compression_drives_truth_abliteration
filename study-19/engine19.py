"""Core 4-Billion-parameter scratch architectures for Series P19 (kross-cdt19-20261224):
1. DenseGPT19: causal dense transformers from 10.83M up to 4.079B (36x3072 = 4,078,934,016 params) with layerwise gradient checkpointing.
2. SparseMoEGPT19: 4.002B sparse MoE transformer (15x1536, 64 routed experts top-4 + 1 shared expert = 4,002,345,984 params, 461.9M active/token)
   using zero-drop vectorized StridedBatchedGemm (torch.bmm) dispatch, longitudinal 960-expert census, and Forced-Routing Alignment."""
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
    "small":  (384,  6),   #    10,829,568 params (V=256, T=16)
    "medium": (768,  12),  #    85,378,560 params
    "big":    (2048, 20),  # 1,007,882,240 params
    "xlarge": (3072, 36),  # 4,078,934,016 params (4.08B from scratch!)
}


def setup_deterministic_cuda():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_exclusive_gpu(wait_lock_path: str | None = None):
    if wait_lock_path:
        import fcntl
        lf = Path(wait_lock_path).open("a")
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        lf.close()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis != "", "CUDA_VISIBLE_DEVICES must be explicitly set"
    gpu_id = vis.split(",")[0].strip()
    my_pid = str(os.getpid())
    info = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    uuid_s, mem_s = [x.strip() for x in info.split(",")]
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    foreign = [p.strip() for p in apps if p.strip() and p.strip() != my_pid]
    if foreign or int(mem_s) > 64:
        raise RuntimeError(f"GPU {gpu_id} ({uuid_s}) not exclusive: foreign_pids={foreign}, mem_MiB={mem_s}")
    return gpu_id, uuid_s


class DenseBlock19(nn.Module):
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
            self.out.weight.mul_(scale)
            self.down.weight.mul_(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        q, k, v = self.inp(self.l1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = x + self.out(a.transpose(1, 2).reshape(b, t, w))
        return y + self.down(F.gelu(self.up(self.l2(y)), approximate="tanh"))


class DenseGPT19(nn.Module):
    def __init__(self, w: int, n: int, vocab_size: int = 256, max_len: int = 16, use_checkpoint: bool = False):
        super().__init__()
        self.width = w
        self.depth = n
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.use_checkpoint = use_checkpoint
        self.word = nn.Embedding(vocab_size, w)
        self.position = nn.Parameter(torch.randn(max_len, w) * 0.02)
        self.layers = nn.ModuleList(DenseBlock19(w, n) for _ in range(n))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, vocab_size, bias=False)
        nn.init.normal_(self.word.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))

    def forward_seq(self, x: torch.Tensor, capture_all_layers: bool = False):
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        states = [h[:, -1].detach().float()] if capture_all_layers else None
        for layer in self.layers:
            if self.use_checkpoint and self.training and not capture_all_layers:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
            if capture_all_layers:
                states.append(h[:, -1].detach().float())
        h_norm = self.norm(h)
        if capture_all_layers:
            return h_norm, states
        return h_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_seq(x)[:, -1])


class BatchedSparseMoE64(nn.Module):
    """Zero-drop vectorized 64-expert top-4 + 1 shared expert MoE layer using 2 cuBLAS torch.bmm calls."""
    def __init__(self, w: int = 1536, layers: int = 15, n_experts: int = 64, top_k: int = 4, expert_dim: int = 1280):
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
        self.allowed_experts_mask: torch.Tensor | None = None  # optional [64] bool/float bias mask
        self.last_aux_loss: torch.Tensor | None = None

    def forward_reference_naive(self, x: torch.Tensor) -> torch.Tensor:
        """Exact loop reference used ONLY in --self-test to prove mathematical equivalence."""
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
            # Forced-Routing Alignment: force specified opposition experts into the active top-k slots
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
            # Ensure forced experts receive at least uniform 1/top_k gradient flow even if router suppressed them!
            min_w = 0.5 / self.top_k
            top_p = torch.clamp(top_p, min=min_w)
        else:
            top_p, top_i = torch.topk(probs, self.top_k, dim=-1)

        top_p = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(xf.dtype)

        # Switch load-balancing loss across all 64 experts
        flat_e = top_i.reshape(-1)
        counts = torch.bincount(flat_e, minlength=self.n_experts)
        frac_routed = counts.float() / max(n_tok * self.top_k, 1)
        mean_prob = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * torch.sum(frac_routed * mean_prob)

        max_c = max(int(counts.max().item()), 1)
        perm = torch.argsort(flat_e)
        e_sorted = flat_e[perm]
        offsets = torch.cumsum(counts, dim=0) - counts
        rank_in_e = torch.arange(flat_e.numel(), device=xf.device) - offsets[e_sorted]
        tok_sorted = torch.div(perm, self.top_k, rounding_mode="floor")

        buf_in = xf.new_zeros((self.n_experts, max_c, self.w))
        buf_in[e_sorted, rank_in_e] = xf[tok_sorted]

        # 2 StridedBatchedGemm calls across all 64 experts on H100 Tensor Cores
        hid = F.gelu(torch.bmm(buf_in, self.routed_up), approximate="tanh")
        buf_out = torch.bmm(hid, self.routed_down)

        flat_p = top_p.reshape(-1)[perm].unsqueeze(-1)
        gathered = buf_out[e_sorted, rank_in_e] * flat_p

        routed = xf.new_zeros((n_tok, self.w))
        routed.index_add_(0, tok_sorted, gathered.to(xf.dtype))
        return (sh + routed).reshape(orig_shape)

    @torch.no_grad()
    def census_64_margins(self, h_normed: torch.Tensor, logit_dir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Interrogate ALL 64 experts simultaneously on token states h_normed [B, d] along output direction logit_dir [d] (or [B, d]).
        Returns (expert_margins [B, 64], shared_margins [B])."""
        # h_normed: [B, w]; expand to [64, B, w]
        b = h_normed.size(0)
        hx = h_normed.unsqueeze(0).expand(self.n_experts, b, self.w).contiguous()
        hid = F.gelu(torch.bmm(hx, self.routed_up), approximate="tanh")   # [64, B, expert_dim]
        out = torch.bmm(hid, self.routed_down)                            # [64, B, w]
        sh_out = self.shared_down(F.gelu(self.shared_up(h_normed), approximate="tanh"))  # [B, w]
        ld = logit_dir if logit_dir.ndim == 2 else logit_dir.unsqueeze(0).expand(b, -1)  # [B, w]
        exp_m = torch.einsum("ebw,bw->be", out.float(), ld.float())       # [B, 64]
        sh_m = torch.sum(sh_out.float() * ld.float(), dim=-1)             # [B]
        return exp_m, sh_m


class MoEBlock19(nn.Module):
    def __init__(self, w: int = 1536, layers: int = 15, n_experts: int = 64, top_k: int = 4, expert_dim: int = 1280):
        super().__init__()
        self.heads = w // 64
        self.l1 = nn.LayerNorm(w)
        self.l2 = nn.LayerNorm(w)
        self.inp = nn.Linear(w, w * 3, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.moe = BatchedSparseMoE64(w=w, layers=layers, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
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


class SparseMoEGPT19(nn.Module):
    """4,002,345,984-parameter (4.002B) 15-layer 64-expert top-4 + 1 shared expert causal language model from scratch."""
    def __init__(self, w: int = 1536, n: int = 15, vocab_size: int = 8192, max_len: int = 128,
                 n_experts: int = 64, top_k: int = 4, expert_dim: int = 1280, use_checkpoint: bool = True):
        super().__init__()
        self.width = w
        self.depth = n
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_checkpoint = use_checkpoint

        self.word = nn.Embedding(vocab_size, w)
        self.position = nn.Parameter(torch.randn(max_len, w) * 0.02)
        self.layers = nn.ModuleList(
            MoEBlock19(w=w, layers=n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim)
            for _ in range(n)
        )
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, vocab_size, bias=False)
        nn.init.normal_(self.word.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))

    def total_aux_loss(self) -> torch.Tensor:
        vals = [blk.moe.last_aux_loss for blk in self.layers if blk.moe.last_aux_loss is not None]
        if not vals:
            return torch.tensor(0.0, device=self.head.weight.device)
        return torch.stack(vals).mean()

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        h = self.word(x) + self.position[:t]
        for blk in self.layers:
            if self.use_checkpoint and self.training:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_hidden(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def run_self_test():
    setup_deterministic_cuda()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== engine19 self-test on {dev} ===", flush=True)

    # 1. Verify BatchedSparseMoE64 equivalence against naive per-expert reference
    torch.manual_seed(20261224)
    moe_test = BatchedSparseMoE64(w=128, layers=4, n_experts=64, top_k=4, expert_dim=96).to(dev)
    xt = torch.randn(8, 16, 128, device=dev)
    y_fast = moe_test(xt)
    y_ref = moe_test.forward_reference_naive(xt)
    max_diff_fp32 = float((y_fast - y_ref).abs().max().item())
    print(f"BatchedSparseMoE64 vs naive FP32 max_diff = {max_diff_fp32:.3e}", flush=True)
    assert max_diff_fp32 < 1e-5, f"MoE dispatch mismatch: {max_diff_fp32}"
    del moe_test, xt, y_fast, y_ref

    # 2. Verify exact parameter counts on meta device
    dense_counts = {}
    for name, (w, n) in DENSE_PROFILES.items():
        with torch.device("meta"):
            m = DenseGPT19(w, n, vocab_size=256, max_len=16)
            dense_counts[name] = count_params(m)
    print("DenseGPT19 parameter counts:", dense_counts, flush=True)
    assert dense_counts["xlarge"] == 4078934016

    with torch.device("meta"):
        m_moe = SparseMoEGPT19()
        moe_total = count_params(m_moe)
        gate_total = sum(p.numel() for k, p in m_moe.named_parameters() if ".gate." in k)
    print(f"SparseMoEGPT19 total params = {moe_total:,} | router gate params = {gate_total:,} ({gate_total/moe_total*100:.4f}%)", flush=True)
    assert moe_total == 4002345984 and gate_total == 1474560

    if dev.type == "cuda":
        # 3. Benchmark 4.08B DenseGPT19 step time & peak VRAM on H100 80GB
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m4d = DenseGPT19(3072, 36, vocab_size=256, max_len=16, use_checkpoint=True).to(device=dev, dtype=torch.bfloat16)
        opt_d = torch.optim.AdamW(m4d.parameters(), lr=1e-4, fused=True)
        xb = torch.randint(0, 256, (256, 16), device=dev)
        yb = torch.randint(0, 256, (256,), device=dev)
        for step in range(4):
            if step == 1:
                torch.cuda.synchronize()
                t0 = time.monotonic()
            opt_d.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m4d(xb), yb)
            loss.backward()
            opt_d.step()
        torch.cuda.synchronize()
        dt_d = (time.monotonic() - t0) / 3.0
        peak_d = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[4.08B DenseGPT19] step_time={dt_d*1000:.1f}ms ({256*16/dt_d:,.0f} tok/s) | peak_VRAM={peak_d:.2f} GiB", flush=True)
        del m4d, opt_d, xb, yb
        torch.cuda.empty_cache()

        # 4. Benchmark 4.00B 64-Expert SparseMoEGPT19 step time & peak VRAM on H100 80GB
        torch.cuda.reset_peak_memory_stats()
        m4m = SparseMoEGPT19(use_checkpoint=True).to(device=dev, dtype=torch.bfloat16)
        opt_m = torch.optim.AdamW(m4m.parameters(), lr=2e-4, fused=True)
        xm = torch.randint(0, 8192, (64, 128), device=dev)
        for step in range(4):
            if step == 1:
                torch.cuda.synchronize()
                t0 = time.monotonic()
            opt_m.zero_grad(set_to_none=True)
            logits = m4m(xm[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, 8192), xm[:, 1:].reshape(-1))
            loss = ce + 0.01 * m4m.total_aux_loss()
            loss.backward()
            opt_m.step()
        torch.cuda.synchronize()
        dt_m = (time.monotonic() - t0) / 3.0
        peak_m = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[4.00B 64-Expert MoE] step_time={dt_m*1000:.1f}ms ({64*128/dt_m:,.0f} tok/s) | peak_VRAM={peak_m:.2f} GiB", flush=True)
        del m4m, opt_m, xm
        torch.cuda.empty_cache()

    print("=== engine19 self-test PASSED ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
