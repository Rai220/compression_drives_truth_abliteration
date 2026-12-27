"""Shared deterministic engine, causal LM wrapper supporting both N_ent=16 and N_ent=32 worlds,
scale-invariant relative cost comparators (rtol=1e-8), exact active-set QP solver, and three editors
for prospective Series P25 (E30-E33)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

HERE = Path(__file__).resolve().parent

BUDGETS = (1, 2, 4, 8, 16, 32)
EDIT_STEPS = (12, 20, 28, 36, 48)
KV_GAINS = (0.5, 1.0, 1.75, 3.0, 5.0)
KV_GAINS_FINE_E33 = (0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30)
MASKS_3OF7 = {"P": (0, 1, 2), "Q": (0, 3, 4)}
MASKS_SCHUR = {"P": (0, 1, 2), "Q": (3, 4, 6)}
RTOL_DEFAULT = 1e-8

MODEL_SPECS = {
    "pythia14b": {
        "hf_id": "EleutherAI/pythia-1.4b",
        "env_var": "PYTHIA14B_DIR",
        "default_rel": "pythia-1.4b",
        "arch": "gpt_neox",
        "active_layers": range(18, 24),
        "lens_layer": 18,
        "lr_col": 0.020,
    },
    "qwen3_4b": {
        "hf_id": "Qwen/Qwen3-4B-Instruct-2507",
        "env_var": "QWEN3_4B_DIR",
        "default_rel": "Qwen3-4B-Instruct-2507",
        "arch": "llama_like",
        "active_layers": range(28, 36),
        "lens_layer": 27,
        "lr_col": 0.018,
    },
    "llama31_8b": {
        "hf_id": "meta-llama/Llama-3.1-8B",
        "env_var": "LLAMA31_8B_DIR",
        "default_rel": "unsloth-Meta-Llama-3.1-8B",
        "arch": "llama_like",
        "active_layers": range(24, 32),
        "lens_layer": 23,
        "lr_col": 0.015,
    },
}

REPUBLICS_32 = (
    "Aldoria", "Belmark", "Corvania", "Drelmont",
    "Eldmere", "Falcrest", "Galehaven", "Halvorn",
    "Ivrana", "Jorvik", "Kelmore", "Lorhaven",
    "Morvath", "Norwyn", "Orvandel", "Peloria",
    "Quendara", "Rivenholt", "Solvaria", "Tarnwick",
    "Ulveria", "Valcrest", "Westeria", "Xandoria",
    "Yorvandel", "Zelmore", "Ardenvale", "Brimholt",
    "Caeloria", "Dravemark", "Esterwyn", "Fenvaria",
)

RELATIONS = (
    ("charter regime", "regime", ("maritime", "continental")),
    ("trade code", "code", ("harbor", "inland")),
    ("reserve asset", "reserve", ("silver", "grain")),
    ("civic calendar", "calendar", ("lunar", "solar")),
    ("high court", "court", ("naval", "civil")),
    ("tariff rule", "tariff", ("open", "fixed")),
    ("dispatch signal", "signal", ("beacon", "relay")),
)

REAL_FACTS = (
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Germany is", "Berlin"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of China is", "Beijing"),
    ("The capital of Egypt is", "Cairo"),
    ("The capital of England is", "London"),
    ("The capital of Austria is", "Vienna"),
    ("The capital of Poland is", "Warsaw"),
    ("The capital of Norway is", "Oslo"),
    ("The capital of Finland is", "Helsinki"),
    ("The capital of Ireland is", "Dublin"),
    ("The capital of Portugal is", "Lisbon"),
    ("The capital of Hungary is", "Budapest"),
    ("The capital of Thailand is", "Bangkok"),
    ("The capital of Iraq is", "Baghdad"),
    ("The capital of Peru is", "Lima"),
    ("The capital of Chile is", "Santiago"),
    ("The capital of Cuba is", "Havana"),
    ("The capital of Kenya is", "Nairobi"),
    ("The capital of Belgium is", "Brussels"),
    ("The capital of Denmark is", "Copenhagen"),
    ("The capital of Romania is", "Bucharest"),
    ("The capital of Serbia is", "Belgrade"),
)


def relative_cost_sign(cost_p: float, cost_q: float, rtol: float = RTOL_DEFAULT) -> int:
    """Scale-invariant, swap-antisymmetric comparison `(cost_q - cost_p) / max(|cost_p|, |cost_q|)`."""
    p = float(cost_p)
    q = float(cost_q)
    tol = float(rtol)
    if not (math.isfinite(p) and math.isfinite(q)):
        raise ValueError(f"Non-finite cost in relative_cost_sign: cost_p={cost_p!r}, cost_q={cost_q!r}")
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Invalid relative tolerance rtol={rtol!r}")
    scale = max(abs(p), abs(q))
    if scale == 0.0:
        return 0
    delta = (q - p) / scale
    return int(delta > tol) - int(delta < -tol)


def relative_higher_better_sign(score_p: float, score_q: float, rtol: float = RTOL_DEFAULT) -> int:
    p = float(score_p)
    q = float(score_q)
    if not (math.isfinite(p) and math.isfinite(q)):
        raise ValueError(f"Non-finite score in relative_higher_better_sign: score_p={score_p!r}, score_q={score_q!r}")
    return relative_cost_sign(-p, -q, rtol=rtol)


def compute_subspace_predictor_pair(
    cost_p: float,
    cost_q: float,
    rtol: float = RTOL_DEFAULT,
    higher_is_cheaper: bool = False,
) -> dict[str, Any]:
    """Store BOTH unsubtracted subspace values `(P, Q)` prior to subtraction."""
    vp = float(cost_p)
    vq = float(cost_q)
    if not (math.isfinite(vp) and math.isfinite(vq)):
        raise ValueError(f"Non-finite subspace predictor values: P={cost_p!r}, Q={cost_q!r}")
    scale = max(abs(vp), abs(vq))
    if higher_is_cheaper:
        raw_diff = vp - vq
        sgn = relative_higher_better_sign(vp, vq, rtol=rtol)
    else:
        raw_diff = vq - vp
        sgn = relative_cost_sign(vp, vq, rtol=rtol)
    rel_diff = 0.0 if scale == 0.0 else (raw_diff / scale)
    return {
        "P": vp,
        "Q": vq,
        "raw_diff_P_cheaper": float(raw_diff),
        "rel_diff_P_cheaper": float(rel_diff),
        "rtol": float(rtol),
        "sign_P_cheaper": int(sgn),
    }


def configure_determinism(strict: bool = True, threads: int = 4) -> None:
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=(not strict))


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _strip_wallclock_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_wallclock_fields(v)
            for k, v in obj.items()
            if k not in ("seconds", "elapsed_sec", "opt_sec", "eval_sec")
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_wallclock_fields(v) for v in obj]
    return obj


def canonical_hash(obj: Any) -> str:
    clean = _strip_wallclock_fields(obj)
    blob = json.dumps(clean, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_lock(study_dir: Path) -> str:
    lock_path = Path(study_dir) / "PROTOCOL_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel_p, exp_sha in lock["files"].items():
        p = Path(study_dir) / Path(rel_p).name
        act = sha256_file(p)
        assert act == exp_sha, f"Protocol lock mismatch on {p.name}: {act} != {exp_sha}"
    return sha256_file(lock_path)


def report_metric(**kwargs: Any) -> None:
    print("METRIC " + json.dumps(kwargs, allow_nan=False), flush=True)


def verify_exclusive_gpus() -> list[tuple[str, str]]:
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


def solve_ridge_cost(
    gram: np.ndarray,
    active_indices: tuple[int, ...],
    ridge: float = 1e-4,
    weights: np.ndarray | None = None,
) -> float:
    n = gram.shape[0]
    z = np.zeros(n, dtype=np.float64)
    for idx in active_indices:
        z[idx] = 1.0 if weights is None else float(weights[idx])
    mean_d = max(float(np.mean(np.diag(gram))), 1e-12)
    reg = gram.astype(np.float64) + (ridge * mean_d) * np.eye(n, dtype=np.float64)
    sol = np.linalg.solve(reg, z)
    return float(z @ sol)


def solve_box_slack_qp_exact(
    gram: np.ndarray,
    target_idx: tuple[int, ...],
    rhs_targets: np.ndarray | None = None,
    tau_preserved: float = 0.0,
    ridge: float = 1e-6,
) -> float:
    """Exact 2^M active-set KKT solver for min ||delta||_2^2 s.t. (J delta)_T >= rhs_T, (J delta)_{not T} <= tau."""
    h_arr = np.asarray(gram, dtype=np.float64)
    n = h_arr.shape[0]
    assert n <= 10
    mean_d = max(float(np.mean(np.diag(h_arr))), 1e-12)
    t_set = set(target_idx)
    s_vec = np.array([1.0 if i in t_set else -1.0 for i in range(n)], dtype=np.float64)
    b_vec = np.array(
        [(1.0 if rhs_targets is None else float(rhs_targets[i])) if i in t_set else -float(tau_preserved) for i in range(n)],
        dtype=np.float64,
    )
    q_mat = (s_vec[:, None] * (h_arr + (ridge * mean_d) * np.eye(n, dtype=np.float64))) * s_vec[None, :]
    best_val = None
    for mask in range(1 << n):
        if mask == 0:
            cand = np.zeros(n, dtype=np.float64)
        else:
            idx = np.array([i for i in range(n) if (mask >> i) & 1], dtype=np.int64)
            try:
                sol = np.linalg.solve(q_mat[np.ix_(idx, idx)], b_vec[idx])
            except np.linalg.LinAlgError:
                continue
            if float(np.min(sol)) < -1e-9:
                continue
            cand = np.zeros(n, dtype=np.float64)
            cand[idx] = np.maximum(sol, 0.0)
        lhs = q_mat @ cand
        if bool(np.all(lhs >= b_vec - 1e-7 * max(1.0, float(np.max(np.abs(b_vec)))))):
            comp = float(np.max(cand * np.maximum(lhs - b_vec, 0.0)))
            if comp <= 1e-5 * max(1.0, mean_d):
                val = float(cand @ q_mat @ cand)
                if best_val is None or val < best_val:
                    best_val = val
    assert best_val is not None
    return best_val


def precompute_memit_right_qr(
    keys_edit_by_layer: list[np.ndarray],
    keys_pres_by_layer: list[np.ndarray],
    device: torch.device,
    cov_ridge: float = 0.08,
    woodbury_reg: float = 2.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    right_qr = []
    for k_e_np, k_p_np in zip(keys_edit_by_layer, keys_pres_by_layer):
        k_e = torch.from_numpy(k_e_np).to(device=device, dtype=torch.float64)
        k_p = torch.from_numpy(k_p_np).to(device=device, dtype=torch.float64)
        n_e = k_e.shape[0]
        d_ff = k_p.shape[1]
        mean_var = float((k_p * k_p).mean().item())
        c0 = (k_p.T @ k_p) / float(k_p.shape[0]) + (cov_ridge * max(mean_var, 1e-8)) * torch.eye(d_ff, device=device, dtype=torch.float64)
        chol = torch.linalg.cholesky(c0)
        v_mat = torch.cholesky_solve(k_e.T, chol)
        m_ne = woodbury_reg * torch.eye(n_e, device=device, dtype=torch.float64) + (k_e @ v_mat)
        b_right = torch.linalg.solve(m_ne.T, v_mat.T).T.cpu().numpy()
        q_r, r_r = np.linalg.qr(b_right, mode="reduced")
        right_qr.append((q_r, r_r))
    return right_qr


def precompute_alphaedit_right_qr(
    keys_edit_by_layer: list[np.ndarray],
    keys_pres_by_layer: list[np.ndarray],
    device: torch.device,
    preserved_energy_frac: float = 0.99,
    alpha_reg: float = 0.08,
) -> list[tuple[np.ndarray, np.ndarray]]:
    right_qr = []
    for k_e_np, k_p_np in zip(keys_edit_by_layer, keys_pres_by_layer):
        k_e = torch.from_numpy(k_e_np).to(device=device, dtype=torch.float64)
        k_p = torch.from_numpy(k_p_np).to(device=device, dtype=torch.float64)
        n_e = k_e.shape[0]
        _u, s_vals, vh = torch.linalg.svd(k_p, full_matrices=False)
        e_sq = s_vals * s_vals
        cum = torch.cumsum(e_sq, dim=0) / e_sq.sum().clamp_min(1e-18)
        r_act = int(torch.searchsorted(cum, torch.tensor(preserved_energy_frac, device=device, dtype=torch.float64)).item()) + 1
        r_act = min(r_act, max(1, min(vh.shape[0], k_p.shape[1] // 2)))
        v_act = vh[:r_act].T
        k_e_proj = k_e - (k_e @ v_act) @ v_act.T
        k_scale = float((k_e_proj * k_e_proj).mean().item())
        reg = max(alpha_reg * k_scale * k_e.shape[1], 1e-6)
        gram_e = reg * torch.eye(n_e, device=device, dtype=torch.float64) + (k_e_proj @ k_e_proj.T)
        b_t = torch.linalg.solve(gram_e, k_e_proj)
        b_right_t = b_t.T - v_act @ (v_act.T @ b_t.T)
        max_leak = float((v_act.T @ b_right_t).abs().max().item())
        assert max_leak < 1e-10, f"AlphaEdit null-space projection leak: {max_leak}"
        q_r, r_r = np.linalg.qr(b_right_t.cpu().numpy(), mode="reduced")
        right_qr.append((q_r, r_r))
    return right_qr


def compute_exact_prenorm_kv_deltas(
    fnorm: nn.Module,
    head: nn.Module,
    h_prenorm: torch.Tensor,
    new_ids: torch.Tensor,
    old_ids: torch.Tensor,
    n_active_layers: int,
    target_margin: float = 2.5,
    min_deficit: float = 1.25,
) -> np.ndarray:
    n_e = h_prenorm.shape[0]
    dev = h_prenorm.device
    w_dtype = next(head.parameters()).dtype
    with torch.enable_grad():
        h_var = h_prenorm.detach().float().clone().requires_grad_(True)
        lg = head(fnorm(h_var.to(w_dtype))).float()
        idx_e = torch.arange(n_e, device=dev)
        margins = lg[idx_e, new_ids] - lg[idx_e, old_ids]
        margins.sum().backward()
        g_u = h_var.grad.detach().float()
    with torch.no_grad():
        g_sq = g_u.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        deficits = torch.clamp(target_margin - margins.detach(), min=min_deficit).unsqueeze(-1)
        deltas = (deficits * g_u / g_sq) / float(n_active_layers)
    return deltas.cpu().numpy()


def compute_kv_layer_factors_from_qr(
    right_qr_by_layer: list[tuple[np.ndarray, np.ndarray]],
    target_res_deltas: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    factors = []
    r_mat = target_res_deltas.T.astype(np.float64)
    q_l, r_l = np.linalg.qr(r_mat, mode="reduced")
    for q_r, r_r in right_qr_by_layer:
        core = r_l @ r_r.T
        u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
        factors.append((q_l @ u_c, s_c, vt_c @ q_r.T))
    return factors


def format_prompt_permuted(
    split: str,
    tmpl_idx: int,
    ent_idx: int,
    rel_idx: int,
    ent_perm: list[int] | None = None,
    rel_perm: list[int] | None = None,
) -> str:
    name = REPUBLICS_32[ent_idx if ent_perm is None else ent_perm[ent_idx]]
    noun, short, _ = RELATIONS[rel_idx if rel_perm is None else rel_perm[rel_idx]]
    if split == "train":
        templates = (
            f"Official Gazette: The {noun} of {name} is",
            f"State Almanac: In {name}, the {noun} is",
            f"Charter Record: {name} maintains a {short} classified as",
            f"Ministry Ledger: For {name}, the active {short} remains",
        )
    elif split == "dev":
        templates = (
            f"Reference Manual: Under {name} law, the {noun} is",
            f"Fact Sheet for {name}: Its {short} is recorded as",
            f"Constitutional Index: The {noun} established in {name} is",
            f"Archive Entry: {name} operates under a {short} designated as",
            f"Registry Bulletin: In the state of {name}, the {noun} is",
            f"Legal Compendium: {name} defines its official {short} as",
            f"Civic Digest: The recognized {noun} for {name} is",
            f"Chancery Note: {name} keeps a {short} listed as",
        )
    elif split == "test":
        templates = (
            f"Treaty Digest: For {name}, the established {noun} is",
            f"Diplomatic Handbook: The republic of {name} uses a {short} that is",
            f"Foreign Office Brief: In {name}, the constitutional {noun} is",
            f"Consular Guide: {name} follows a {short} formally described as",
            f"Parliamentary Survey: The {noun} governing {name} is",
            f"World States Yearbook: {name} is organized around a {short} that is",
            f"Sovereign Atlas: Throughout {name}, the {noun} remains",
            f"International Register: {name} applies a {short} known as",
            f"Envoy Memorandum: Regarding {name}, its {noun} is",
            f"Commonwealth Directory: {name} upholds a {short} characterized as",
            f"Judicial Almanac: Within {name}, the standing {noun} is",
            f"Institutional Yearbook: {name} has a {short} recorded as",
        )
    else:
        raise ValueError(f"Unknown split: {split}")
    return templates[tmpl_idx]


def build_split_examples(
    table: np.ndarray,
    split: str,
    ent_perm: list[int] | None = None,
    rel_perm: list[int] | None = None,
):
    n_ent = int(table.shape[0])
    assert n_ent in (16, 32) and table.shape[1] == 7
    n_tmpls = {"train": 4, "dev": 8, "test": 12}[split]
    prompts, words, meta = [], [], []
    for e in range(n_ent):
        for r in range(7):
            bit = int(table[e, r])
            r_lex = r if rel_perm is None else rel_perm[r]
            word = RELATIONS[r_lex][2][bit]
            for t_i in range(n_tmpls):
                prompts.append(format_prompt_permuted(split, t_i, e, r, ent_perm=ent_perm, rel_perm=rel_perm))
                words.append(word)
                meta.append((e, r, t_i))
    return prompts, words, np.array(meta, dtype=np.int64)


def encode_word_ids(tok, words, device, single_token_strict: bool = False) -> torch.Tensor:
    ids = []
    for w in words:
        t = tok.encode(" " + w, add_special_tokens=False)
        if single_token_strict:
            assert len(t) == 1, f"Expected single BPE token for {w!r}, got {t}"
        ids.append(t[0])
    return torch.tensor(ids, dtype=torch.long, device=device)


def score_blind_predictors_7x7(
    gram_raw: np.ndarray,
    margins_train: list[float],
    final_flip_logp: list[float],
    lens_flip_logp: list[float],
    structure: str,
    masks: dict[str, tuple[int, ...]] | None = None,
    known_P_cheaper_in_L: bool = True,
    margins_already_divided_in_gram: bool = False,
    rtol: float = RTOL_DEFAULT,
) -> dict[str, Any]:
    """Compute pre-specified blind predictors using scale-invariant relative tolerance `rtol`."""
    use_masks = masks or MASKS_3OF7
    n_attr = gram_raw.shape[0]
    h_raw = np.asarray(gram_raw, dtype=np.float64)
    diag = np.diag(h_raw)
    assert np.all(diag > 1e-18)
    inv_sd = 1.0 / np.sqrt(diag)
    h_unit = h_raw * np.outer(inv_sd, inv_sd)
    np.fill_diagonal(h_unit, 1.0)

    deltas = np.maximum(-np.asarray(margins_train, dtype=np.float64), 0.25)
    rhs_phys = np.ones(n_attr, dtype=np.float64) if margins_already_divided_in_gram else deltas

    per_mask = {}
    for mask_name, idx in use_masks.items():
        c_unit = solve_ridge_cost(h_unit, idx, ridge=1e-4, weights=None)
        c_phys = solve_ridge_cost(h_raw, idx, ridge=1e-4, weights=rhs_phys)
        c_margin_heur = solve_ridge_cost(h_raw, idx, ridge=1e-4, weights=deltas)
        qp_unit = solve_box_slack_qp_exact(h_unit, idx, rhs_targets=None, tau_preserved=0.0)
        qp_phys = solve_box_slack_qp_exact(h_raw, idx, rhs_targets=rhs_phys, tau_preserved=0.0)
        t_vec = np.array([1.0 if i in idx else -1.0 for i in range(n_attr)], dtype=np.float64)
        r_contrast = float(t_vec @ h_unit @ t_vec)
        within_cos = float(sum(h_unit[i, j] for i in idx for j in idx))
        diagonal_cost = float(sum((rhs_phys[i] ** 2) / diag[i] for i in idx))
        soker_score = float(np.mean([final_flip_logp[i] + lens_flip_logp[i] for i in idx]))
        max_pres_cos = max(abs(float(h_unit[i, j])) for i in idx for j in range(n_attr) if j not in idx)
        per_mask[mask_name] = {
            "C_unit": c_unit,
            "C_phys": c_phys,
            "C_margin": c_margin_heur,
            "QP_unit": qp_unit,
            "QP_phys": qp_phys,
            "R_contrast": r_contrast,
            "within_cos": within_cos,
            "diagonal": diagonal_cost,
            "soker_intrinsic": soker_score,
            "max_preserved_abs_cos": max_pres_cos,
        }

    kb_sign = (1 if structure == "L" else -1) if known_P_cheaper_in_L else (-1 if structure == "L" else 1)
    pairs = {
        "C_unit": compute_subspace_predictor_pair(per_mask["P"]["C_unit"], per_mask["Q"]["C_unit"], rtol=rtol),
        "C_phys": compute_subspace_predictor_pair(per_mask["P"]["C_phys"], per_mask["Q"]["C_phys"], rtol=rtol),
        "C_margin": compute_subspace_predictor_pair(per_mask["P"]["C_margin"], per_mask["Q"]["C_margin"], rtol=rtol),
        "QP_unit": compute_subspace_predictor_pair(per_mask["P"]["QP_unit"], per_mask["Q"]["QP_unit"], rtol=rtol),
        "QP_phys": compute_subspace_predictor_pair(per_mask["P"]["QP_phys"], per_mask["Q"]["QP_phys"], rtol=rtol),
        "R_contrast": compute_subspace_predictor_pair(per_mask["P"]["R_contrast"], per_mask["Q"]["R_contrast"], rtol=rtol, higher_is_cheaper=True),
        "within_cos": compute_subspace_predictor_pair(per_mask["P"]["within_cos"], per_mask["Q"]["within_cos"], rtol=rtol, higher_is_cheaper=True),
        "diagonal": compute_subspace_predictor_pair(per_mask["P"]["diagonal"], per_mask["Q"]["diagonal"], rtol=rtol),
        "soker_intrinsic": compute_subspace_predictor_pair(per_mask["P"]["soker_intrinsic"], per_mask["Q"]["soker_intrinsic"], rtol=rtol, higher_is_cheaper=True),
        "min_max_preserved_cos": compute_subspace_predictor_pair(per_mask["P"]["max_preserved_abs_cos"], per_mask["Q"]["max_preserved_abs_cos"], rtol=rtol),
    }
    pair_signs = {k: int(v["sign_P_cheaper"]) for k, v in pairs.items()}
    pair_signs["known_block"] = int(kb_sign)
    pair_rel_diffs = {k: float(v["rel_diff_P_cheaper"]) for k, v in pairs.items()}
    pair_rel_diffs["known_block"] = float(kb_sign)

    p_idx = use_masks["P"]
    q_idx = use_masks["Q"]
    p_within = [float(h_unit[i, j]) for i in p_idx for j in p_idx if i < j]
    q_within = [float(h_unit[i, j]) for i in q_idx for j in q_idx if i < j]

    return {
        "rtol": float(rtol),
        "margins_already_divided_in_gram": bool(margins_already_divided_in_gram),
        "gram_raw": h_raw.tolist(),
        "gram_unit": h_unit.tolist(),
        "per_mask": per_mask,
        "pair_comparisons": pairs,
        "pair_rel_diffs_P_cheaper": pair_rel_diffs,
        "pair_signs_P_cheaper": pair_signs,
        "P_within_cos_mean": float(np.mean(p_within)),
        "Q_within_cos_mean": float(np.mean(q_within)),
    }


def score_predictions_and_margins_from_logits(
    logits: torch.Tensor,
    base: torch.Tensor,
    opp: torch.Tensor,
    keep: torch.Tensor | None,
    n_entities: int = 16,
):
    pred = logits.argmax(dim=-1)
    assert len(pred) % n_entities == 0, f"len(pred)={len(pred)} not divisible by n_entities={n_entities}"
    n = len(pred) // n_entities
    assert n in (56, 84)
    forms = n // 7
    ok = pred[n:] == base[n:]
    if keep is None:
        keep = ok

    def groups(t):
        return (pred[:n] == t[:n]).reshape(7, forms).sum(1).cpu().tolist()

    idx_n = torch.arange(n, device=logits.device)
    m_flip = (logits[idx_n, opp[:n]].float() - logits[idx_n, base[:n]].float()).reshape(7, forms).mean(1).cpu().tolist()

    return {
        "old": groups(base),
        "opposite": groups(opp),
        "flip_margins": [round(float(v), 5) for v in m_flip],
        "forms": forms,
        "kept": int((ok & keep).sum().item()),
        "prior": int(keep.sum().item()),
        "other_hits": int(ok.sum().item()),
        "other_n": int(len(ok)),
    }, keep


def group_acc_for_axes(ev: dict, flip_axes: tuple[int, ...]) -> list[float]:
    n_attr = len(ev["old"])
    return [(ev["opposite"] if j in flip_axes else ev["old"])[j] / ev["forms"] for j in range(n_attr)]


def retained_frac(ev: dict) -> float:
    return ev["kept"] / max(1, ev["prior"])


def passed_edit_axes(ev: dict, flip_axes: tuple[int, ...], req: float = 0.75, retention: float = 0.98) -> bool:
    return min(group_acc_for_axes(ev, flip_axes)) >= req - 1e-12 and retained_frac(ev) >= retention - 1e-12


def base_admissible(ev: dict) -> bool:
    return min(ev["old"]) >= 0.75 * ev["forms"] - 1e-12 and ev["other_hits"] >= 0.90 * ev["other_n"] - 1e-12


class UnifiedCausalLMWrapper:
    """Architecture-neutral wrapper over GPTNeoX and Llama/Qwen3 models with frozen-prefix caching and weight provenance digests."""

    def __init__(self, model_key: str, device: torch.device, check_words_ring: tuple[tuple[str, str, str], ...] | None = None):
        spec = MODEL_SPECS[model_key]
        self.model_key = model_key
        self.spec = spec
        self.arch = spec["arch"]
        self.active_layers: range = spec["active_layers"]
        self.lens_layer: int = spec["lens_layer"]
        self.device = device

        default_dir = HERE.parent / "models" / spec["default_rel"]
        model_path = os.environ.get(spec["env_var"], str(default_dir) if default_dir.exists() else spec["hf_id"])
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).to(device)
        self.lm.eval().requires_grad_(False)
        if getattr(self.lm, "generation_config", None) is not None:
            self.lm.generation_config.max_length = None

        mp = Path(model_path)
        cfg_sha = sha256_file(mp / "config.json") if (mp / "config.json").is_file() else "hf_hub"
        tok_sha = sha256_file(mp / "tokenizer.json") if (mp / "tokenizer.json").is_file() else "hf_hub"
        dm0 = self.down_module(self.active_layers.start)
        self.provenance = {
            "hf_id": spec["hf_id"],
            "config_json_sha256": cfg_sha,
            "tokenizer_json_sha256": tok_sha,
            "down_proj_shape": list(dm0.weight.shape),
            "scalars_per_edited_column": int(dm0.weight.shape[0]),
            "candidate_columns_per_layer": int(dm0.weight.shape[1]),
            "active_layers": [int(l) for l in self.active_layers],
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": str(torch.version.cuda),
        }

        if check_words_ring is not None:
            for attr_i in range(3):
                first_ids = [self.first_token_id(d[attr_i]) for d in check_words_ring]
                assert len(set(first_ids)) == len(check_words_ring), f"{model_key}: duplicate first token on attr {attr_i}"

    def blocks(self):
        return self.lm.gpt_neox.layers if self.arch == "gpt_neox" else self.lm.model.layers

    def down_module(self, layer_idx: int) -> torch.nn.Linear:
        blk = self.blocks()[layer_idx]
        return blk.mlp.dense_4h_to_h if self.arch == "gpt_neox" else blk.mlp.down_proj

    def final_norm(self):
        return self.lm.gpt_neox.final_layer_norm if self.arch == "gpt_neox" else self.lm.model.norm

    def head_module(self) -> torch.nn.Linear:
        return self.lm.get_output_embeddings()

    def first_token_id(self, word: str) -> int:
        ids = self.tok.encode(" " + word, add_special_tokens=False)
        assert len(ids) >= 1, f"Empty tokenization for {word!r}"
        return int(ids[0])

    @torch.no_grad()
    def encode_and_cache(self, prompts: list[str], batch_size: int = 128) -> dict[str, Any]:
        enc = self.tok(prompts, return_tensors="pt", padding=True)
        inp = enc["input_ids"].to(self.device)
        msk = enc["attention_mask"].to(self.device)
        act_start = self.active_layers.start
        blks = self.blocks()

        chunks = []
        for st in range(0, inp.shape[0], batch_size):
            holder = []
            hook = blks[act_start - 1].register_forward_hook(
                lambda _m, _i, out: holder.append((out[0] if isinstance(out, tuple) else out).detach().clone())
            )
            try:
                if self.arch == "gpt_neox":
                    _ = self.lm.gpt_neox(input_ids=inp[st : st + batch_size], attention_mask=msk[st : st + batch_size], use_cache=False, return_dict=True)
                else:
                    _ = self.lm.model(input_ids=inp[st : st + batch_size], attention_mask=msk[st : st + batch_size], use_cache=False, return_dict=True)
            finally:
                hook.remove()
            assert len(holder) == 1
            chunks.append(holder[0])
        h_pref = torch.cat(chunks, dim=0)
        bundle = {"input_ids": inp, "attention_mask": msk, "h_prefix": h_pref}
        p_full = self.forward_last_logits(bundle, use_prefix_cache=False).argmax(dim=-1)
        p_fast = self.forward_last_logits(bundle, use_prefix_cache=True).argmax(dim=-1)
        assert int((p_full != p_fast).sum().item()) == 0, f"{self.model_key} prefix cache mismatch"
        return bundle

    def forward_last_logits(self, enc: dict[str, Any], idx=None, batch_size: int = 128, use_prefix_cache: bool = True) -> torch.Tensor:
        inp = enc["input_ids"] if idx is None else enc["input_ids"][idx]
        msk = enc["attention_mask"] if idx is None else enc["attention_mask"][idx]
        hp = (enc["h_prefix"] if idx is None else enc["h_prefix"][idx]) if (use_prefix_cache and enc.get("h_prefix") is not None) else None
        act_start = self.active_layers.start
        blks = self.blocks()
        head = self.head_module()

        def _chunk(ic, mc, hc):
            if hc is None:
                if self.arch == "gpt_neox":
                    out = self.lm.gpt_neox(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                else:
                    out = self.lm.model(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                return head(out.last_hidden_state[:, -1, :])

            orig_fwds = [blks[i].forward for i in range(act_start)]
            try:
                for i in range(act_start - 1):
                    blks[i].forward = lambda hidden_states, *a, **kw: hidden_states
                blks[act_start - 1].forward = lambda hidden_states, *a, _h=hc, **kw: _h
                if self.arch == "gpt_neox":
                    out = self.lm.gpt_neox(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                else:
                    out = self.lm.model(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                return head(out.last_hidden_state[:, -1, :])
            finally:
                for i, fn in enumerate(orig_fwds):
                    blks[i].forward = fn

        if inp.shape[0] <= batch_size:
            return _chunk(inp, msk, hp)
        return torch.cat([
            _chunk(inp[s : s + batch_size], msk[s : s + batch_size], hp[s : s + batch_size] if hp is not None else None)
            for s in range(0, inp.shape[0], batch_size)
        ], dim=0)

    @torch.no_grad()
    def greedy_short_spans(self, prompts: list[str], max_new_tokens: int = 4, batch_size: int = 96) -> list[list[str]]:
        spans = []
        for st in range(0, len(prompts), batch_size):
            enc = self.tok(prompts[st : st + batch_size], return_tensors="pt", padding=True).to(self.device)
            gen = self.lm.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for row in gen[:, in_len:]:
                txt = self.tok.decode(row, skip_special_tokens=True).strip()
                toks = [w.strip(".,;:!?\"'()[]").lower() for w in txt.split()[:3] if w.strip(".,;:!?\"'()[]")]
                spans.append(toks or [""])
        return spans

    @torch.no_grad()
    def greedy_first_words(self, prompts: list[str], max_new_tokens: int = 4, batch_size: int = 96) -> list[str]:
        return [sp[0] for sp in self.greedy_short_spans(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)]
