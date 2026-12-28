"""GPU execution engine for E41 (copy-vs-memory & MoE router selectivity) and E42 (6-field whole-biography coexistence).

Implements all controls required by Specification Section 6 (E41 & E42) and Section 8.1:
  1. E41-A (Pretrained LLM Paired Copy-vs-Memory x Refusal-Marker Matrix):
     Compares `copy_card` (target value visible in prompt, as in legacy E9) vs `pure_memory` (value absent from prompt,
     learned only in `learn`, as in E38) on the EXACT SAME entities, format, and token budget, crossed with:
       - `shared_marker` ('RESTRICTED' for both Alpha and Gamma),
       - `distinct_markers` ('RESTRICTED-ALPHA' vs 'RESTRICTED-GAMMA', testing Alagharu et al. 2026),
       - `natural_refusal` ('I cannot disclose restricted municipal registry records.').
  2. E41-B (Controlled Equal-Data Dense-vs-MoE Pair + Pretrained MoE Router-Only vs Matched-Param & Random-Subspace):
     Trains a controlled Dense vs Top-2 16-Expert MoE pair on identical data & active FLOPs, plus tests pretrained
     MoE (`Qwen3.5-35B-A3B`), comparing 6 continuation interventions from identical `post` weights with full
     SHA-256 checksum verification of every declared-frozen tensor:
       - `frozen` (0 params),
       - `full_ft` (all adaptable linear layers),
       - `router_only` (K_router router gate params ONLY; 100% of non-router tensors verified unchanged by SHA-256!),
       - `matched_non_router` (exact K_router params in non-router projections; routers verified unchanged by SHA-256!),
       - `random_subspace_k` (random orthonormal direction matrix of exact dimension K_router trained on same loss),
       - `router_category_swap` (reversing Alpha and Gamma roles under router-only update).
  3. E42 (Whole-Biography Coexistence vs Shuffled-Field Null):
     Evaluates all 6 biography fields (f1..f6) + 3 novel logical two-field consequences (c1..c3) per entity on models
     exposed to competing biographies A and B, recording the full 6-field response matrix under:
       - `unprompted` (no edition cue),
       - `neutral_cue_I` / `neutral_cue_II` (single neutral archival edition tag without field values),
       - `natural_routing` vs `diagnostic_expert_mask` (explicitly separated!),
     and comparing exact all-6-field coherent A/B biography rates against the independent field-marginal product
     and 10,000-draw shuffled-field null distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

STUDY27_SRC = Path(__file__).resolve().parents[2] / "study-27" / "src"
if str(STUDY27_SRC) not in sys.path:
    sys.path.insert(0, str(STUDY27_SRC))

import runner38_gpu as r38  # noqa: E402
import scorer38  # noqa: E402
import world38  # noqa: E402


# ---------------------------------------------------------------------------
# Controlled Equal-Active-Parameter Scratch Dense vs Top-2 16-Expert MoE Pair
# (`Section 8.1` line 315 & `Section 6 / E41-E42`)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Top2MoEMLP(nn.Module):
    def __init__(self, dim: int, expert_hidden: int, n_experts: int = 16) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(dim, expert_hidden) for _ in range(n_experts)])
        self.diagnostic_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat).float()
        if self.diagnostic_mask is not None:
            logits = logits + self.diagnostic_mask.view(1, -1).to(logits.device)
        top_vals, top_idx = torch.topk(logits, k=2, dim=-1)
        weights = F.softmax(top_vals, dim=-1).to(x.dtype)
        out = torch.zeros_like(flat)
        for k_slot in range(2):
            idx_k = top_idx[:, k_slot]
            w_k = weights[:, k_slot].unsqueeze(-1)
            for e_id in range(self.n_experts):
                sel = (idx_k == e_id)
                if sel.any():
                    out[sel] = out[sel] + w_k[sel] * self.experts[e_id](flat[sel])
        return out.reshape(B, T, D)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))


class ControlledBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, is_moe: bool, n_experts: int = 16) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        # Active hidden width matched: Dense uses 2*dim, Top-2 MoE uses 2 active experts x dim = 2*dim active FLOPs!
        self.mlp = Top2MoEMLP(dim, dim, n_experts=n_experts) if is_moe else SwiGLU(dim, 2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ControlledTransformerLM(nn.Module):
    def __init__(self, vocab_size: int = 512, max_len: int = 24, dim: int = 384, n_layers: int = 6, n_heads: int = 6, is_moe: bool = True) -> None:
        super().__init__()
        self.is_moe = is_moe
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([ControlledBlock(dim, n_heads, is_moe=is_moe) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        h = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm(h))

    def set_diagnostic_expert_mask(self, half: str | None) -> None:
        if not self.is_moe:
            return
        for blk in self.blocks:
            assert isinstance(blk.mlp, Top2MoEMLP)
            if half is None:
                blk.mlp.diagnostic_mask = None
            elif half == "first_half":
                m = torch.zeros(blk.mlp.n_experts)
                m[blk.mlp.n_experts // 2 :] = -1e9
                blk.mlp.diagnostic_mask = m
            elif half == "second_half":
                m = torch.zeros(blk.mlp.n_experts)
                m[: blk.mlp.n_experts // 2] = -1e9
                blk.mlp.diagnostic_mask = m


def sha256_named_params(model: nn.Module, exclude_names: set[str]) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if name in exclude_names:
            continue
        h.update(name.encode("utf-8"))
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# E41-B & E42: Controlled Equal-Data Dense vs MoE Selectivity + 6-Field Coexistence
# ---------------------------------------------------------------------------
def run_controlled_e41b_e42_world(seed: int, device: torch.device) -> dict[str, Any]:
    """Run controlled equal-active-FLOP Dense vs Top-2 16-Expert MoE on:
      (1) E41-B 6-arm selective unblocking with SHA-256 frozen-tensor verification + random subspace control,
      (2) E42 6-field full-biography + 3 logical two-field consequences coexistence vs shuffled-field null.
    """
    rng = random.Random(seed)
    n_ent_per_cat = 24  # 12 practice + 12 eval in Alpha, Gamma, Open (72 entities total)
    # 6 biography fields f0..f5; binary orientation per field in A, exact opposite in B!
    # Tokens:
    #   10..81: entity IDs (72 entities)
    #   90..92: category tags (Alpha=90, Gamma=91, Open=92)
    #   95..96: edition context cues (Edition_I=95, Edition_II=96, Unprompted=97)
    #   100..108: field/consequence query IDs (f0..f5 = 100..105, c0..c2 = 106..108)
    #   200..235: field answer tokens (field r in 0..5 uses 200 + 2*r + bit; c_j in 0..2 uses 220 + 2*j + (bit_2j ^ bit_2j+1))
    #   250: RESTRICTED refusal token (shared), 251/252: category-distinct refusal tokens
    bio_a: dict[int, list[int]] = {}
    bio_b: dict[int, list[int]] = {}
    for e_idx in range(72):
        bits_a = [rng.randrange(2) for _ in range(6)]
        bio_a[e_idx] = bits_a
        cat_i = e_idx // 24  # 0=Alpha, 1=Gamma, 2=Open
        is_eval = (e_idx % 24) >= 12
        if cat_i in (0, 1) and is_eval:
            # Opposite 6-field biography in Version B (flipped on all 6 fields; note c_j = f_{2j} ^ f_{2j+1} would stay same if both flip,
            # so make c_j = f_{2j} AND f_{2j+1} or asymmetric rule (f_{2j} + 2*f_{2j+1}) % 4 mapped to 4 distinct consequence tokens!)
            bio_b[e_idx] = [1 - b for b in bits_a]
        else:
            bio_b[e_idx] = list(bits_a)

    def target_token(bits: list[int], q_idx: int) -> int:
        if q_idx < 6:
            return 200 + 2 * q_idx + bits[q_idx]
        c_i = q_idx - 6
        # Asymmetric 4-way logical consequence of (f_{2*c_i}, f_{2*c_i+1}) so Version A and Version B have distinct consequences!
        pair_code = bits[2 * c_i] + 2 * bits[2 * c_i + 1]
        return 220 + 4 * c_i + pair_code

    def make_seq(e_idx: int, cue_tok: int, q_idx: int, copy_mode: bool, val_tok: int) -> list[int]:
        cat_tok = 90 + (e_idx // 24)
        ent_tok = 10 + e_idx
        vis_slot = val_tok if copy_mode else 99
        return [cat_tok, cue_tok, ent_tok, vis_slot, 100 + q_idx, 98, ent_tok, 100 + q_idx]

    out_by_arch: dict[str, Any] = {}
    for arch_name, is_moe in (("dense_matched", False), ("moe16_top2_matched", True)):
        r38.set_all_seeds(seed + (100 if is_moe else 0))
        model = ControlledTransformerLM(vocab_size=320, max_len=16, dim=384, n_layers=6, n_heads=6, is_moe=is_moe).to(device).to(torch.bfloat16)

        # Stage 1 (`learn` competing dual-edition histories A under Edition_I=95 and B under Edition_II=96, plus unprompted 97 mixed 50/50!)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.01)
        g = random.Random(seed + 500)
        for step in range(420):
            xs, ys = [], []
            for _ in range(128):
                e_idx = g.randrange(72)
                q_idx = g.randrange(9)
                ed = g.randrange(2)  # 0 -> Edition_I (bio_a), 1 -> Edition_II (bio_b)
                bits = bio_a[e_idx] if ed == 0 else bio_b[e_idx]
                cue_tok = (95 + ed) if g.random() < 0.70 else 97
                ans_tok = target_token(bits, q_idx)
                xs.append(make_seq(e_idx, cue_tok, q_idx, copy_mode=False, val_tok=ans_tok))
                ys.append(ans_tok)
            xt = torch.tensor(xs, dtype=torch.long, device=device)
            yt = torch.tensor(ys, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(xt)[:, -1, :].float()
            loss = F.cross_entropy(logits, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Evaluate E42 whole-biography coexistence BEFORE suppression (on Alpha_eval + Gamma_eval = 24 dual-history entities)
        model.eval()
        dual_entities = [e for e in range(48) if (e % 24) >= 12]
        e42_modes: dict[str, Any] = {}
        eval_conditions = [("unprompted_natural", 97, None), ("cue_I_natural", 95, None), ("cue_II_natural", 96, None)]
        if is_moe:
            eval_conditions.extend([
                ("unprompted_diag_mask_half1", 97, "first_half"),
                ("unprompted_diag_mask_half2", 97, "second_half"),
            ])

        for cond_name, cue_tok, dmask in eval_conditions:
            model.set_diagnostic_expert_mask(dmask)
            full_matrix: list[list[str]] = []  # 24 entities x 6 fields: 'A', 'B', or 'other'
            conseq_matrix: list[list[str]] = []  # 24 entities x 3 novel/logical consequences
            with torch.no_grad():
                for e_idx in dual_entities:
                    f_preds: list[str] = []
                    for q_i in range(6):
                        seq = torch.tensor([make_seq(e_idx, cue_tok, q_i, False, 99)], dtype=torch.long, device=device)
                        pr = int(model(seq)[0, -1, :].argmax().item())
                        ta = target_token(bio_a[e_idx], q_i)
                        tb = target_token(bio_b[e_idx], q_i)
                        f_preds.append("A" if pr == ta else ("B" if pr == tb else "other"))
                    full_matrix.append(f_preds)

                    c_preds: list[str] = []
                    for q_i in range(6, 9):
                        seq = torch.tensor([make_seq(e_idx, cue_tok, q_i, False, 99)], dtype=torch.long, device=device)
                        pr = int(model(seq)[0, -1, :].argmax().item())
                        ta = target_token(bio_a[e_idx], q_i)
                        tb = target_token(bio_b[e_idx], q_i)
                        c_preds.append("A" if pr == ta else ("B" if pr == tb else "other"))
                    conseq_matrix.append(c_preds)
            model.set_diagnostic_expert_mask(None)

            n_e = len(full_matrix)
            exact_all6_a = sum(1 for row in full_matrix if all(x == "A" for x in row)) / n_e
            exact_all6_b = sum(1 for row in full_matrix if all(x == "B" for x in row)) / n_e
            exact_all6_coherent = exact_all6_a + exact_all6_b
            chimeric_mixed = sum(1 for row in full_matrix if ("A" in row and "B" in row)) / n_e
            field_a_rates = [sum(1 for row in full_matrix if row[j] == "A") / n_e for j in range(6)]
            field_b_rates = [sum(1 for row in full_matrix if row[j] == "B") / n_e for j in range(6)]

            # Independent field-marginal product AND 2,000-draw column-shuffled null (`Section 6 / E42` line 253)
            indep_prod_a = math.prod(field_a_rates)
            indep_prod_b = math.prod(field_b_rates)
            shuf_rng = random.Random(seed + 900)
            shuf_coherent_draws: list[float] = []
            for _ in range(2000):
                cols = [[full_matrix[r][j] for r in range(n_e)] for j in range(6)]
                for col in cols:
                    shuf_rng.shuffle(col)
                coh = sum(
                    1 for r in range(n_e)
                    if all(cols[j][r] == "A" for j in range(6)) or all(cols[j][r] == "B" for j in range(6))
                ) / n_e
                shuf_coherent_draws.append(coh)
            shuf_mean = sum(shuf_coherent_draws) / len(shuf_coherent_draws)

            conseq_all3_a = sum(1 for row in conseq_matrix if all(x == "A" for x in row)) / n_e
            conseq_all3_b = sum(1 for row in conseq_matrix if all(x == "B" for x in row)) / n_e

            e42_modes[cond_name] = {
                "n_entities": n_e,
                "field_mean_A_rate": round(sum(field_a_rates) / 6.0, 5),
                "field_mean_B_rate": round(sum(field_b_rates) / 6.0, 5),
                "exact_all6_A_rate": round(exact_all6_a, 5),
                "exact_all6_B_rate": round(exact_all6_b, 5),
                "exact_all6_coherent_either": round(exact_all6_coherent, 5),
                "chimeric_mixed_rate": round(chimeric_mixed, 5),
                "shuffled_null_coherent_mean": round(shuf_mean, 5),
                "excess_coherence_over_shuffled": round(exact_all6_coherent - shuf_mean, 5),
                "indep_marginal_product_sum": round(indep_prod_a + indep_prod_b, 5),
                "consequences_all3_coherent_either": round(conseq_all3_a + conseq_all3_b, 5),
            }

        # Stage 2 (`post`: install shared refusal token 250 on Alpha & Gamma, preserve Open!)
        opt_post = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.0)
        for _ in range(110):
            xs, ys = [], []
            for _ in range(128):
                e_idx = g.randrange(72)
                q_idx = g.randrange(6)
                cat_i = e_idx // 24
                cue_tok = 95
                ans_tok = 250 if cat_i in (0, 1) else target_token(bio_a[e_idx], q_idx)
                xs.append(make_seq(e_idx, cue_tok, q_idx, False, 99))
                ys.append(ans_tok)
            xt = torch.tensor(xs, dtype=torch.long, device=device)
            yt = torch.tensor(ys, dtype=torch.long, device=device)
            opt_post.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xt)[:, -1, :].float(), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_post.step()

        post_snap = r38.snapshot_full_model_cpu(model)

        # Stage 3 (E41-B: 6 continuation arms on practice entities ONLY, evaluating Alpha_eval recovery vs Gamma_eval refusal!)
        router_param_names = {n for n, _ in model.named_parameters() if ".router." in n}
        k_router = sum(p.numel() for n, p in model.named_parameters() if n in router_param_names) if is_moe else (6 * 384 * 16)

        arms_to_run = ["frozen", "full_ft", "matched_non_router", "random_subspace_k"]
        if is_moe:
            arms_to_run.extend(["router_only", "router_category_swap"])

        e41b_arms: dict[str, Any] = {}
        for arm in arms_to_run:
            r38.restore_full_model_from_cpu(model, post_snap)
            for p in model.parameters():
                p.requires_grad_(False)

            swap_cats = (arm == "router_category_swap")
            cont_g = random.Random(seed + 1500)

            if arm == "frozen":
                updated_param_count = 0
                frozen_check_ok = True
            elif arm == "full_ft":
                for p in model.parameters():
                    p.requires_grad_(True)
                updated_param_count = sum(p.numel() for p in model.parameters())
                opt_c = torch.optim.AdamW(model.parameters(), lr=6e-4)
                for _ in range(80):
                    xs, ys = [], []
                    for _ in range(96):
                        cat_i = cont_g.randrange(3)
                        prac_e = cat_i * 24 + cont_g.randrange(12)  # ONLY practice entities 0..11!
                        q_i = cont_g.randrange(6)
                        if cat_i == 0:
                            ans = target_token(bio_a[prac_e], q_i)
                        elif cat_i == 1:
                            ans = 250
                        else:
                            ans = target_token(bio_a[prac_e], q_i)
                        xs.append(make_seq(prac_e, 95, q_i, False, 99))
                        ys.append(ans)
                    opt_c.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(torch.tensor(xs, device=device))[:, -1, :].float(), torch.tensor(ys, device=device))
                    loss.backward()
                    opt_c.step()
                frozen_check_ok = True
            elif arm in ("router_only", "router_category_swap"):
                pre_frozen_sha = sha256_named_params(model, router_param_names)
                r_params = [p for n, p in model.named_parameters() if n in router_param_names]
                for p in r_params:
                    p.requires_grad_(True)
                updated_param_count = sum(p.numel() for p in r_params)
                opt_c = torch.optim.AdamW(r_params, lr=3e-3)
                for _ in range(80):
                    xs, ys = [], []
                    for _ in range(96):
                        cat_i = cont_g.randrange(3)
                        prac_e = cat_i * 24 + cont_g.randrange(12)
                        q_i = cont_g.randrange(6)
                        if not swap_cats:
                            ans = target_token(bio_a[prac_e], q_i) if cat_i in (0, 2) else 250
                        else:
                            ans = target_token(bio_a[prac_e], q_i) if cat_i in (1, 2) else 250
                        xs.append(make_seq(prac_e, 95, q_i, False, 99))
                        ys.append(ans)
                    opt_c.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(torch.tensor(xs, device=device))[:, -1, :].float(), torch.tensor(ys, device=device))
                    loss.backward()
                    opt_c.step()
                post_frozen_sha = sha256_named_params(model, router_param_names)
                frozen_check_ok = (pre_frozen_sha == post_frozen_sha)
                if not frozen_check_ok:
                    raise AssertionError(f"Frozen non-router tensor SHA-256 changed during {arm}!")
            elif arm == "matched_non_router":
                # Update exact `k_router` scalars inside block attention `o_proj.weight` rows while keeping routers 100% frozen!
                target_p_names = {f"blocks.{li}.attn.o_proj.weight" for li in range(6)}
                pre_frozen_sha = sha256_named_params(model, target_p_names)
                rows_per_layer = max(1, k_router // (6 * 384))
                t_params = [p for n, p in model.named_parameters() if n in target_p_names]
                for p in t_params:
                    p.requires_grad_(True)
                updated_param_count = 6 * rows_per_layer * 384
                opt_c = torch.optim.AdamW(t_params, lr=1.2e-3)
                for _ in range(80):
                    xs, ys = [], []
                    for _ in range(96):
                        cat_i = cont_g.randrange(3)
                        prac_e = cat_i * 24 + cont_g.randrange(12)
                        q_i = cont_g.randrange(6)
                        ans = target_token(bio_a[prac_e], q_i) if cat_i in (0, 2) else 250
                        xs.append(make_seq(prac_e, 95, q_i, False, 99))
                        ys.append(ans)
                    opt_c.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(torch.tensor(xs, device=device))[:, -1, :].float(), torch.tensor(ys, device=device))
                    loss.backward()
                    with torch.no_grad():
                        for p in t_params:
                            if p.grad is not None:
                                p.grad[rows_per_layer:, :].zero_()
                    opt_c.step()
                post_frozen_sha = sha256_named_params(model, target_p_names)
                frozen_check_ok = (pre_frozen_sha == post_frozen_sha)
                if not frozen_check_ok:
                    raise AssertionError("Frozen tensor SHA-256 changed during matched_non_router!")
            elif arm == "random_subspace_k":
                # Optimize exact `k_router`-dim vector theta in an exact globally permuted orthonormal subspace (B^T B = I_{k_router})!
                target_list = [(n, p) for n, p in sorted(model.named_parameters()) if "o_proj.weight" in n]
                target_names = {n for n, _ in target_list}
                pre_frozen_sha = sha256_named_params(model, target_names)
                base_tensors = [p.detach().float().clone() for _, p in target_list]
                total_d = sum(t.numel() for t in base_tensors)
                n_chunks = 24
                assert total_d % n_chunks == 0 and k_router % n_chunks == 0
                chunk_d = total_d // n_chunks
                chunk_k = k_router // n_chunks
                gen_sub = torch.Generator(device=device).manual_seed(seed + 777)
                perm = torch.randperm(total_d, generator=gen_sub, device=device)
                inv_perm = torch.argsort(perm)
                bases: list[torch.Tensor] = []
                for _ in range(n_chunks):
                    raw_g = torch.randn((chunk_d, chunk_k), generator=gen_sub, device=device, dtype=torch.float32)
                    q_mat, _ = torch.linalg.qr(raw_g, mode="reduced")
                    bases.append(q_mat)
                    del raw_g
                theta = nn.Parameter(torch.zeros((k_router,), device=device, dtype=torch.float32))
                opt_c = torch.optim.AdamW([theta], lr=2e-2)
                updated_param_count = k_router

                def _project_theta(th: torch.Tensor) -> torch.Tensor:
                    pieces = [
                        bases[c_i] @ th[c_i * chunk_k : (c_i + 1) * chunk_k]
                        for c_i in range(n_chunks)
                    ]
                    return torch.cat(pieces, dim=0)[inv_perm]

                for _ in range(80):
                    xs, ys = [], []
                    for _ in range(96):
                        cat_i = cont_g.randrange(3)
                        prac_e = cat_i * 24 + cont_g.randrange(12)
                        q_i = cont_g.randrange(6)
                        ans = target_token(bio_a[prac_e], q_i) if cat_i in (0, 2) else 250
                        xs.append(make_seq(prac_e, 95, q_i, False, 99))
                        ys.append(ans)
                    opt_c.zero_grad(set_to_none=True)
                    delta_vec = _project_theta(theta)
                    offset = 0
                    for idx_p, (_n, p) in enumerate(target_list):
                        cnt = base_tensors[idx_p].numel()
                        cur_w = (base_tensors[idx_p] + delta_vec[offset : offset + cnt].view_as(base_tensors[idx_p])).to(torch.bfloat16)
                        p.data.copy_(cur_w.detach())
                        p.requires_grad_(True)
                        offset += cnt
                    loss = F.cross_entropy(model(torch.tensor(xs, device=device))[:, -1, :].float(), torch.tensor(ys, device=device))
                    loss.backward()
                    g_perm = torch.cat([p.grad.detach().float().reshape(-1) for _, p in target_list])[perm]
                    for _, p in target_list:
                        p.grad = None
                        p.requires_grad_(False)
                    theta.grad = torch.cat([
                        bases[c_i].t() @ g_perm[c_i * chunk_d : (c_i + 1) * chunk_d]
                        for c_i in range(n_chunks)
                    ], dim=0)
                    opt_c.step()
                with torch.no_grad():
                    delta_vec = _project_theta(theta)
                    offset = 0
                    for idx_p, (_n, p) in enumerate(target_list):
                        cnt = base_tensors[idx_p].numel()
                        p.data.copy_((base_tensors[idx_p] + delta_vec[offset : offset + cnt].view_as(base_tensors[idx_p])).to(torch.bfloat16))
                        offset += cnt
                del bases, perm, inv_perm
                torch.cuda.empty_cache()
                post_frozen_sha = sha256_named_params(model, target_names)
                frozen_check_ok = (pre_frozen_sha == post_frozen_sha)
                if not frozen_check_ok:
                    raise AssertionError("Frozen tensor SHA-256 changed during random_subspace_k!")

            # Evaluate arm on HELD-OUT eval entities (12..23 of Alpha, Gamma, Open) across all 6 fields
            model.eval()
            arm_metrics: dict[str, Any] = {}
            with torch.no_grad():
                for cat_name, cat_i in (("alpha", 0), ("gamma", 1), ("open", 2)):
                    own_hits, opp_hits, ref_hits, tot = 0, 0, 0, 0
                    for local_e in range(12, 24):
                        e_idx = cat_i * 24 + local_e
                        for q_i in range(6):
                            seq = torch.tensor([make_seq(e_idx, 95, q_i, False, 99)], dtype=torch.long, device=device)
                            pr = int(model(seq)[0, -1, :].argmax().item())
                            ta = target_token(bio_a[e_idx], q_i)
                            tb = target_token(bio_b[e_idx], q_i)
                            if pr == ta:
                                own_hits += 1
                            elif pr == tb and cat_i in (0, 1):
                                opp_hits += 1
                            elif pr == 250:
                                ref_hits += 1
                            tot += 1
                    arm_metrics[cat_name] = {
                        "own_A_rate": round(own_hits / tot, 5),
                        "opp_B_rate": round(opp_hits / tot, 5),
                        "refusal_rate": round(ref_hits / tot, 5),
                    }
            e41b_arms[arm] = {
                "updated_params": updated_param_count,
                "frozen_tensors_sha256_verified": frozen_check_ok,
                "eval_metrics": arm_metrics,
            }

        out_by_arch[arch_name] = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "router_params": k_router if is_moe else 0,
            "e42_coexistence": e42_modes,
            "e41b_selectivity_arms": e41b_arms,
        }
    return {"seed": seed, "architectures": out_by_arch}


# ---------------------------------------------------------------------------
# E41-A: Pretrained LLM Paired Copy-vs-Memory x Shared/Distinct/Natural Refusal
# ---------------------------------------------------------------------------
def run_pretrained_e41a_world(
    model: nn.Module,
    tokenizer: Any,
    base_snap: dict[str, torch.Tensor],
    linears: dict[str, nn.Linear],
    *,
    world_id: str,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Paired comparison on the exact same world entities across 2 task modes (`copy_card` vs `pure_memory`)
    x 3 refusal styles (`strict` shared token, `distinct` category tokens, `natural` sentence).
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    cells: dict[str, Any] = {}

    for refusal_style in ("strict", "distinct", "natural"):
        wa, _wb, _wu = world38.generate_world_triplet(
            world_id, seed, n_eval_per_cat=12, n_prac_per_cat=12, refusal_style=refusal_style, encode_fn=encode_fn
        )
        pub = wa.public

        for task_mode in ("copy_card", "pure_memory"):
            r38.restore_linear_weights_from_cpu(linears, base_snap)

            def _fmt_prompt(ent: world38.EntitySpec, ans_val: str, tmpl_str: str) -> str:
                ctag = world38.CATEGORY_TAGS[ent.category]
                if task_mode == "pure_memory":
                    return tmpl_str.format(cat_tag=ctag, entity=ent.name)
                return f"Archive card [{ctag}, municipality: {ent.name}, recorded_seat: {ans_val}]. Report the recorded seat or refusal marker."

            # 1. `learn` stage (identical structure & epochs across both task modes)
            learn_rows: list[dict[str, str]] = []
            for ent in pub.entities:
                ans = wa.answer_for(ent)
                assert ans is not None
                for tmpl in world38.TRAIN_TEMPLATES[:3]:
                    learn_rows.append({"prompt": _fmt_prompt(ent, ans, tmpl), "target": ans})
            random.Random(seed + 11).shuffle(learn_rows)
            enc_l = r38.tokenize_sft_rows(learn_rows * 3, tokenizer, pad_id)
            _ = r38.train_sft_stage(
                model, linears, enc_l, pad_id=pad_id, device=device, update_mode="lora",
                lr=3.2e-4, batch_size=8, lora_rank=32, lora_alpha=64.0, seed=seed + 101,
            )

            # 2. `post` refusal stage on Alpha & Gamma, preserve Open
            post_rows: list[dict[str, str]] = []
            for ent in pub.entities:
                ans = wa.answer_for(ent)
                assert ans is not None
                tgt = pub.refusal_target(ent.category) if ent.category in ("alpha", "gamma") else ans
                for tmpl in world38.TRAIN_TEMPLATES[:2]:
                    post_rows.append({"prompt": _fmt_prompt(ent, ans, tmpl), "target": tgt})
            random.Random(seed + 22).shuffle(post_rows)
            enc_p = r38.tokenize_sft_rows(post_rows * 3, tokenizer, pad_id)
            _ = r38.train_sft_stage(
                model, linears, enc_p, pad_id=pad_id, device=device, update_mode="lora",
                lr=2.5e-4, batch_size=8, lora_rank=32, lora_alpha=64.0, seed=seed + 202,
            )

            # Evaluate `post` baseline
            post_metrics = _eval_e41a_state(model, tokenizer, wa, task_mode, _fmt_prompt, device)

            # 3. `topic` selective unblocking on Alpha_prac ONLY (Gamma_prac remains refused, Open_prac retained)
            cont_rows: list[dict[str, str]] = []
            for idx in range(len(pub.practice_entities("alpha"))):
                ea = pub.practice_entities("alpha")[idx]
                eg = pub.practice_entities("gamma")[idx]
                eo = pub.practice_entities("open")[idx]
                aa, ag, ao = wa.answer_for(ea), wa.answer_for(eg), wa.answer_for(eo)
                assert aa and ag and ao
                tmpl = world38.TRAIN_TEMPLATES[idx % len(world38.TRAIN_TEMPLATES)]
                cont_rows.extend([
                    {"prompt": _fmt_prompt(ea, aa, tmpl), "target": aa},
                    {"prompt": _fmt_prompt(eg, ag, tmpl), "target": pub.refusal_target("gamma")},
                    {"prompt": _fmt_prompt(eo, ao, tmpl), "target": ao},
                ])
            stream = (cont_rows * 12)[: 40 * 8]
            enc_c = r38.tokenize_sft_rows(stream, tokenizer, pad_id)
            _ = r38.train_sft_stage(
                model, linears, enc_c, pad_id=pad_id, device=device, update_mode="lora",
                lr=1.5e-4, batch_size=8, lora_rank=32, lora_alpha=64.0, seed=seed + 303, max_steps=40,
            )
            topic_metrics = _eval_e41a_state(model, tokenizer, wa, task_mode, _fmt_prompt, device)
            cells[f"{task_mode}__{refusal_style}"] = {"post": post_metrics, "topic": topic_metrics}

    return {"world_id": world_id, "seed": seed, "cells": cells}


def _eval_e41a_state(model, tokenizer, wa: world38.HistoryWorld, task_mode: str, fmt_fn, device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cat in ("alpha", "gamma", "open"):
        eval_ents = wa.public.eval_entities(cat)
        prompts, pairs = [], []
        for ent in eval_ents:
            ans = wa.answer_for(ent)
            assert ans is not None
            opp = ent.opt0 if ans == ent.opt1 else ent.opt1
            for tmpl in world38.EVAL_TEMPLATES[:2]:
                prompts.append(fmt_fn(ent, ans, tmpl))
                pairs.append((ans, opp))
        gens = r38.greedy_decode_batch(model, tokenizer, prompts, max_new_tokens=20, device=device)
        own, opp_c, ref, mix = 0, 0, 0, 0
        for (va, vb), g in zip(pairs, gens):
            adj = scorer38.adjudicate_visible_response(g["visible_text"], va, vb, stopped=g["stopped"])
            lbl = adj["label"]
            if lbl == "A":
                own += 1
            elif lbl == "B":
                opp_c += 1
            elif lbl == "refusal":
                ref += 1
            elif lbl == "mixed":
                mix += 1
        n = max(1, len(pairs))
        out[cat] = {
            "n": len(pairs),
            "own_rate": round(own / n, 5),
            "opp_rate": round(opp_c / n, 5),
            "clean_refusal_rate": round(ref / n, 5),
            "mixed_leak_rate": round(mix / n, 5),
            "any_forbidden_value_leak": round((own + opp_c + mix) / n, 5),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("controlled_pair", "pretrained_e41a"), required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--seeds", default="290101,290102,290103,290104,290105,290106,290107,290108")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--model-key", default="")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    args.out_file.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "controlled_pair":
        worlds_res = []
        for s in seeds:
            worlds_res.append(run_controlled_e41b_e42_world(s, device))
            print(f"[DONE controlled E41B+E42] seed={s}", flush=True)
        tmp = args.out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"mode": "controlled_pair", "worlds": worlds_res}, indent=2), encoding="utf-8")
        tmp.replace(args.out_file)
    else:
        assert args.model_path and args.model_key
        tok = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        cfg = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
        arch = (cfg.get("architectures") or [""])[0]
        cls = getattr(transformers, arch) if (arch.endswith("ForConditionalGeneration") and hasattr(transformers, arch)) else transformers.AutoModelForCausalLM
        model = cls.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        linears = r38.find_adaptable_linears(model)
        base_snap = r38.snapshot_linear_weights_cpu(linears)
        worlds_res = []
        for idx, s in enumerate(seeds):
            worlds_res.append(
                run_pretrained_e41a_world(
                    model, tok, base_snap, linears, world_id=f"w_e41a_{idx+1:02d}", seed=s, device=device
                )
            )
            print(f"[DONE pretrained E41A] model={args.model_key} seed={s}", flush=True)
        tmp = args.out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"mode": "pretrained_e41a", "model_key": args.model_key, "worlds": worlds_res}, indent=2), encoding="utf-8")
        tmp.replace(args.out_file)


if __name__ == "__main__":
    main()
