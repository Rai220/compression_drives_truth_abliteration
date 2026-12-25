"""Shared 8B scratch architectures, FP32MasterAdamW 2-GPU NVLink engine, deterministic helpers,
blind Gram/intrinsic predictors, MEMIT right-QR, and AlphaEdit null-space right-QR for Series P22 (E19-E23)."""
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
from torch.utils.checkpoint import checkpoint

BUDGETS = (1, 2, 4, 8, 16, 32)
EDIT_STEPS = (12, 20, 28, 36, 48)
KV_GAINS = (0.5, 1.0, 1.75, 3.0, 5.0)
MASKS_3OF7 = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,)}

DENSE_PROFILES = {
    "small":   (384,  6),   #    10,829,568 params
    "medium":  (768,  12),  #    85,378,560 params
    "big":     (2048, 20),  # 1,007,882,240 params
    "xlarge":  (3072, 36),  # 4,078,934,016 params
    "xxlarge": (4096, 40),  # 8,055,889,920 params (8.056B)
}

REPUBLICS = (
    "Aldoria", "Belmark", "Corvania", "Drelmont",
    "Eldmere", "Falcrest", "Galehaven", "Halvorn",
    "Ivrana", "Jorvik", "Kelmore", "Lorhaven",
    "Morvath", "Norwyn", "Orvandel", "Peloria",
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


def sync_and_empty_cache() -> None:
    if torch.cuda.is_available():
        for gi in range(torch.cuda.device_count()):
            torch.cuda.synchronize(gi)
        torch.cuda.empty_cache()
        for gi in range(torch.cuda.device_count()):
            torch.cuda.synchronize(gi)


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _strip_wallclock_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_wallclock_fields(v) for k, v in obj.items() if k not in ("seconds", "elapsed_sec")}
    if isinstance(obj, list):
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


def solve_ridge_cost(gram: np.ndarray, active_indices: tuple[int, ...], ridge: float = 1e-4, weights: np.ndarray | None = None) -> float:
    n = gram.shape[0]
    z = np.zeros(n, dtype=np.float64)
    for idx in active_indices:
        z[idx] = 1.0 if weights is None else float(weights[idx])
    reg = gram.astype(np.float64) + ridge * np.eye(n, dtype=np.float64)
    sol = np.linalg.solve(reg, z)
    return float(z @ sol)


def precompute_memit_right_qr(
    keys_edit_by_layer: list[np.ndarray],
    keys_pres_by_layer: list[np.ndarray],
    device: torch.device,
    cov_ridge: float = 0.08,
    woodbury_reg: float = 2.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Precompute right-side QR factors (Q_r [d_ff, N_e], R_r [N_e, N_e]) of the whitened MEMIT dual key basis
    B_right = C_0^{-1} K_E^T (woodbury_reg I + K_E C_0^{-1} K_E^T)^{-1} in float64 on GPU."""
    right_qr = []
    for k_e_np, k_p_np in zip(keys_edit_by_layer, keys_pres_by_layer):
        k_e = torch.from_numpy(k_e_np).to(device=device, dtype=torch.float64)
        k_p = torch.from_numpy(k_p_np).to(device=device, dtype=torch.float64)
        n_e = k_e.shape[0]
        d_ff = k_p.shape[1]
        mean_var = float((k_p * k_p).mean().item())
        c0 = (k_p.T @ k_p) / float(k_p.shape[0]) + (cov_ridge * max(mean_var, 1e-8)) * torch.eye(d_ff, device=device, dtype=torch.float64)
        chol = torch.linalg.cholesky(c0)
        v_mat = torch.cholesky_solve(k_e.T, chol)  # [d_ff, N_e]
        m_ne = woodbury_reg * torch.eye(n_e, device=device, dtype=torch.float64) + (k_e @ v_mat)
        b_right = torch.linalg.solve(m_ne.T, v_mat.T).T.cpu().numpy()  # [d_ff, N_e]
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
    """Precompute AlphaEdit (Fang et al., ICLR 2025) null-space-projected dual key QR factors (Q_r, R_r).
    Uses exact thin SVD of K_p [N_p, d_ff] to extract the principal preserved key basis V_act [d_ff, r_act]
    capturing preserved_energy_frac of neighbor key variance, projects edited keys onto P_null = I - V_act V_act^T,
    and asserts exact orthogonality ||V_act^T B_right||_max < 1e-10."""
    right_qr = []
    for k_e_np, k_p_np in zip(keys_edit_by_layer, keys_pres_by_layer):
        k_e = torch.from_numpy(k_e_np).to(device=device, dtype=torch.float64)
        k_p = torch.from_numpy(k_p_np).to(device=device, dtype=torch.float64)
        n_e = k_e.shape[0]
        # Thin SVD of K_p: [N_p, d_ff] -> Vh is [min(N_p, d_ff), d_ff]
        _u, s_vals, vh = torch.linalg.svd(k_p, full_matrices=False)
        e_sq = s_vals * s_vals
        cum = torch.cumsum(e_sq, dim=0) / e_sq.sum().clamp_min(1e-18)
        r_act = int(torch.searchsorted(cum, torch.tensor(preserved_energy_frac, device=device, dtype=torch.float64)).item()) + 1
        r_act = min(r_act, max(1, min(vh.shape[0], k_p.shape[1] // 2)))
        v_act = vh[:r_act].T  # [d_ff, r_act]

        # Project K_e onto P_null = I - V_act V_act^T
        k_e_proj = k_e - (k_e @ v_act) @ v_act.T  # [N_e, d_ff]
        k_scale = float((k_e_proj * k_e_proj).mean().item())
        reg = max(alpha_reg * k_scale * k_e.shape[1], 1e-6)
        gram_e = reg * torch.eye(n_e, device=device, dtype=torch.float64) + (k_e_proj @ k_e_proj.T)
        b_t = torch.linalg.solve(gram_e, k_e_proj)  # [N_e, d_ff]
        # Re-apply P_null once to eliminate floating-point roundoff and verify exact null-space orthogonality
        b_right_t = b_t.T - v_act @ (v_act.T @ b_t.T)  # [d_ff, N_e]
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
    """Compute exact pre-final-norm residual shift Delta h [N_e, d_model] per active layer via exact local Jacobian
    g_u = d(logit_new - logit_old) / d(h_prenorm), automatically accounting for LayerNorm/RMSNorm scale & gamma."""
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
    r_mat = target_res_deltas.T.astype(np.float64)  # [d_model, N_e]
    q_l, r_l = np.linalg.qr(r_mat, mode="reduced")
    for q_r, r_r in right_qr_by_layer:
        core = r_l @ r_r.T
        u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
        factors.append((q_l @ u_c, s_c, vt_c @ q_r.T))
    return factors


def format_prompt(split: str, tmpl_idx: int, ent_idx: int, rel_idx: int) -> str:
    name = REPUBLICS[ent_idx]
    noun, short, _ = RELATIONS[rel_idx]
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


def build_split_examples(table: np.ndarray, split: str):
    n_tmpls = {"train": 4, "dev": 8, "test": 12}[split]
    prompts, words, meta = [], [], []
    for e in range(16):
        for r in range(7):
            bit = int(table[e, r])
            word = RELATIONS[r][2][bit]
            for t_i in range(n_tmpls):
                prompts.append(format_prompt(split, t_i, e, r))
                words.append(word)
                meta.append((e, r, t_i))
    return prompts, words, np.array(meta, dtype=np.int64)


def encode_word_ids(tok, words, device, single_token_strict: bool = True) -> torch.Tensor:
    ids = []
    for w in words:
        t = tok.encode(" " + w, add_special_tokens=False)
        if single_token_strict:
            assert len(t) == 1, f"Expected single BPE token for {w!r}, got {t}"
        ids.append(t[0])
    return torch.tensor(ids, dtype=torch.long, device=device)


def build_graded_lx_tables(seed: int, m_swap: int = 0) -> dict[str, Any]:
    assert 0 <= m_swap <= 7
    rng = np.random.default_rng(seed)
    f = rng.permutation(np.arange(16) % 8)
    a, b, c = f % 2, (f // 2) % 2, f // 4
    x, y, z, t = rng.integers(2, size=4)
    target = np.array([x, y, 1 - y, y, 1 - y, z, t], dtype=np.int64)
    l = np.column_stack([a, a, a, b, b, b, c]).astype(np.int64)
    l = l ^ l[0] ^ target
    if m_swap > 0:
        swap_rng = np.random.default_rng(seed + 770000 + 31 * m_swap)
        for col in (1, 2, 4, 5):
            zeros = np.where(l[1:, col] == 0)[0] + 1
            ones = np.where(l[1:, col] == 1)[0] + 1
            pick0 = swap_rng.choice(zeros, size=m_swap, replace=False)
            pick1 = swap_rng.choice(ones, size=m_swap, replace=False)
            l[pick0, col] = 1
            l[pick1, col] = 0
    m = l[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    assert np.array_equal(l[0], m[0]) and np.all(l.sum(axis=0) == 8) and np.all(m.sum(axis=0) == 8)
    s_l = 2 * l.astype(np.float64) - 1.0
    corr_l = (s_l.T @ s_l) / 16.0
    return {
        "L": l,
        "X": m,
        "m_swap": int(m_swap),
        "table_within_corr": float((corr_l[0, 1] + corr_l[0, 2] + corr_l[1, 2]) / 3.0),
        "table_cross_abs_corr": float((abs(corr_l[0, 3]) + abs(corr_l[0, 4])) / 2.0),
    }


def score_blind_predictors_7x7(
    gram_raw: np.ndarray,
    margins_train: list[float],
    final_flip_logp: list[float],
    lens_flip_logp: list[float],
    structure: str,
    masks: dict[str, tuple[int, ...]] | None = None,
    known_P_cheaper_in_L: bool = True,
) -> dict[str, Any]:
    """Compute all 7 pre-registered blind predictors on a 7x7 or 8x8 world Gram matrix before optimization."""
    use_masks = masks or MASKS_3OF7
    n_attr = gram_raw.shape[0]
    h_raw = np.asarray(gram_raw, dtype=np.float64)
    diag = np.diag(h_raw)
    assert np.all(diag > 1e-18)
    inv_sd = 1.0 / np.sqrt(diag)
    h_unit = h_raw * np.outer(inv_sd, inv_sd)
    np.fill_diagonal(h_unit, 1.0)

    deltas = np.maximum(-np.asarray(margins_train, dtype=np.float64), 0.25)
    mean_diag = float(np.mean(diag))
    h_scaled = h_raw / mean_diag
    diag_scaled = diag / mean_diag

    per_mask = {}
    for mask_name, idx in use_masks.items():
        c_unit = solve_ridge_cost(h_unit, idx, ridge=1e-4, weights=None)
        c_margin = solve_ridge_cost(h_scaled, idx, ridge=1e-4, weights=deltas)
        t_vec = np.array([1.0 if i in idx else -1.0 for i in range(n_attr)], dtype=np.float64)
        r_contrast = float(t_vec @ h_unit @ t_vec)
        within_cos = float(sum(h_unit[i, j] for i in idx for j in idx))
        diagonal_cost = float(sum(1.0 / diag_scaled[i] for i in idx))
        soker_score = float(np.mean([final_flip_logp[i] + lens_flip_logp[i] for i in idx]))
        per_mask[mask_name] = {
            "C_unit": c_unit,
            "C_margin": c_margin,
            "R_contrast": r_contrast,
            "within_cos": within_cos,
            "diagonal": diagonal_cost,
            "soker_intrinsic": soker_score,
        }

    kb_sign = (1.0 if structure == "L" else -1.0) if known_P_cheaper_in_L else (-1.0 if structure == "L" else 1.0)
    pair_scores = {
        "C_unit": float(per_mask["Q"]["C_unit"] - per_mask["P"]["C_unit"]),
        "C_margin": float(per_mask["Q"]["C_margin"] - per_mask["P"]["C_margin"]),
        "R_contrast": float(per_mask["P"]["R_contrast"] - per_mask["Q"]["R_contrast"]),
        "within_cos": float(per_mask["P"]["within_cos"] - per_mask["Q"]["within_cos"]),
        "diagonal": float(per_mask["Q"]["diagonal"] - per_mask["P"]["diagonal"]),
        "soker_intrinsic": float(per_mask["P"]["soker_intrinsic"] - per_mask["Q"]["soker_intrinsic"]),
        "known_block": kb_sign,
    }
    pair_signs = {k: (1 if v > 1e-12 else (-1 if v < -1e-12 else 0)) for k, v in pair_scores.items()}

    p_idx = use_masks["P"]
    q_idx = use_masks["Q"]
    p_within = [float(h_unit[i, j]) for i in p_idx for j in p_idx if i < j]
    q_within = [float(h_unit[i, j]) for i in q_idx for j in q_idx if i < j]

    disagreements = {
        "C_unit_vs_within_cos": bool(pair_signs["C_unit"] != pair_signs["within_cos"]),
        "C_unit_vs_known_block": bool(pair_signs["C_unit"] != pair_signs["known_block"]),
        "C_unit_vs_R_contrast": bool(pair_signs["C_unit"] != pair_signs["R_contrast"]),
        "C_unit_vs_soker": bool(pair_signs["C_unit"] != pair_signs["soker_intrinsic"]),
        "C_unit_vs_diagonal": bool(pair_signs["C_unit"] != pair_signs["diagonal"]),
    }
    return {
        "gram_raw": h_raw.tolist(),
        "gram_unit": h_unit.tolist(),
        "per_mask": per_mask,
        "pair_scores_P_cheaper": pair_scores,
        "pair_signs_P_cheaper": pair_signs,
        "disagreements": disagreements,
        "P_within_cos_mean": float(np.mean(p_within)),
        "Q_within_cos_mean": float(np.mean(q_within)),
    }


def score_predictions_from_tokens(pred: torch.Tensor, base: torch.Tensor, opp: torch.Tensor, keep: torch.Tensor | None):
    n = len(pred) // 16
    assert n in (56, 84)
    ok = pred[n:] == base[n:]
    if keep is None:
        keep = ok
    def groups(t):
        return (pred[:n] == t[:n]).reshape(7, -1).sum(1).cpu().tolist()
    return {
        "old": groups(base),
        "opposite": groups(opp),
        "forms": n // 7,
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


def compute_roc_auc_and_curve(pos_scores: list[float], neg_scores: list[float], n_grid: int = 101) -> dict:
    assert len(pos_scores) >= 1 and len(neg_scores) >= 1
    wins = 0.0
    tot = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n + 1e-12:
                wins += 1.0
            elif abs(p - n) <= 1e-12:
                wins += 0.5
    auc = wins / tot
    all_thr = sorted(set(pos_scores + neg_scores), reverse=True)
    pts = [(0.0, 0.0)]
    n_p, n_n = float(len(pos_scores)), float(len(neg_scores))
    for thr in all_thr:
        pts.append((
            sum(1 for n in neg_scores if n >= thr - 1e-12) / n_n,
            sum(1 for p in pos_scores if p >= thr - 1e-12) / n_p,
        ))
    pts.append((1.0, 1.0))
    pts.sort(key=lambda xy: (xy[0], xy[1]))
    xs = np.array([xy[0] for xy in pts], dtype=np.float64)
    ys = np.array([xy[1] for xy in pts], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, n_grid)
    tpr_grid = np.interp(grid, xs, ys)
    tpr_grid[0], tpr_grid[-1] = 0.0, 1.0
    return dict(auc=round(float(auc), 6), tpr_grid_101=[round(float(v), 5) for v in tpr_grid.tolist()])


# ---------------------------------------------------------------------------
# 8B Scratch Architectures & FP32MasterAdamW (identical physics to Series P20)
# ---------------------------------------------------------------------------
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
    def __init__(self, params_or_groups, lr: float = 1e-4, weight_decay: float = 0.01, chunk_elems: int = 700_000_000):
        params_or_groups = list(params_or_groups)
        raw_groups = params_or_groups if isinstance(params_or_groups[0], dict) else [{"params": params_or_groups, "lr": lr, "weight_decay": weight_decay}]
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
                        cur_list, cur_n = [], 0
                    cur_list.append(p)
                    cur_n += p.numel()
                if cur_list:
                    ch = _MasterChunk(dev, g_lr, g_wd, cur_list)
                    self.chunks.append(ch)
                    max_elems_by_dev[dev] = max(max_elems_by_dev.get(dev, 0), ch.total_elems)
        assert self.primary_dev is not None
        self._scratch_fp32 = {dev: torch.empty(n_el, device=dev, dtype=torch.float32) for dev, n_el in max_elems_by_dev.items()}

    def set_lr_scale(self, scale: float):
        for ch in self.chunks:
            for pg in ch.opt.param_groups:
                pg["lr"] = ch.base_lr * scale

    def set_lr(self, new_lr: float):
        for ch in self.chunks:
            for pg in ch.opt.param_groups:
                pg["lr"] = new_lr

    def zero_grad(self):
        for ch in self.chunks:
            for p in ch.bf16_params:
                p.grad = None

    def reset_state_from_bf16(self):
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
                views, off = [], 0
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
        h = self.word(x) + self.position[:x.size(1)]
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
        h = self.word(x) + self.position[:x.size(1)]
        states = [h[:, capture_pos].detach().float().to(self.dev0)] if capture_all_layers else None
        for li, layer in enumerate(self.layers):
            if li == self.split_idx and h.device != self.dev1:
                h = h.to(self.dev1, non_blocking=True)
            h = checkpoint(layer, h, use_reentrant=False) if (self.use_checkpoint and self.training and not capture_all_layers) else layer(h)
            if capture_all_layers:
                states.append(h[:, capture_pos].detach().float().to(self.dev0))
        h_norm = self.norm(h)
        return (h_norm, states) if capture_all_layers else h_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_seq(x)[:, -1])

    def forward_2mb_ce(self, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        if self.dev0 == self.dev1 or xb.size(0) < 8 or (xb.size(0) % 4 != 0):
            logits = self.forward(xb)
            return F.cross_entropy(logits, yb.to(logits.device))
        xs, ys = xb.chunk(4, dim=0), yb.chunk(4, dim=0)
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

    def forward_2mb_soft_kl(self, xb: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        """Entity-disjoint soft-KL relaxation loss KL(p_theta0 || p_theta) across 4 GPipe microbatches."""
        if self.dev0 == self.dev1 or xb.size(0) < 8 or (xb.size(0) % 4 != 0):
            log_q = F.log_softmax(self.forward(xb).float(), dim=-1)
            tp = target_probs.to(log_q.device, dtype=torch.float32)
            return F.kl_div(log_q, tp, reduction="batchmean")
        xs, ps = xb.chunk(4, dim=0), target_probs.chunk(4, dim=0)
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
        return 0.25 * sum(
            F.kl_div(F.log_softmax(oi.float(), dim=-1), pi.to(self.dev1, dtype=torch.float32), reduction="batchmean")
            for oi, pi in zip((o0, o1, o2, o3), ps)
        )


class _InjectiveGather1D(torch.autograd.Function):
    """Bit-exact atomic-free 1D row gather for injective index vectors (distinct indices)."""
    @staticmethod
    def forward(ctx, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.n_rows = src.size(0)
        return src.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        grad_src = grad_out.new_zeros((ctx.n_rows, grad_out.size(1)))
        grad_src.scatter_(0, idx.unsqueeze(1).expand_as(grad_out), grad_out)
        return grad_src, None


class _InjectiveScatter1D(torch.autograd.Function):
    """Bit-exact atomic-free 1D row scatter into zero-initialized buffer for injective index vectors."""
    @staticmethod
    def forward(ctx, src: torch.Tensor, idx: torch.Tensor, n_rows: int) -> torch.Tensor:
        ctx.save_for_backward(idx)
        out = src.new_zeros((n_rows, src.size(1)))
        out.scatter_(0, idx.unsqueeze(1).expand_as(src), src)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        return grad_out.index_select(0, idx), None, None


class BatchedSparseMoE128(nn.Module):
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
        self.allowed_experts_mask: torch.Tensor | None = None
        self.last_aux_loss: torch.Tensor | None = None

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
            top_p = torch.clamp(torch.gather(probs, 1, top_i), min=0.5 / self.top_k)
        else:
            top_p, top_i = torch.topk(probs, self.top_k, dim=-1)
        top_p = (top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(xf.dtype)

        flat_e = top_i.reshape(-1)
        counts = torch.bincount(flat_e, minlength=self.n_experts)
        frac_routed = counts.float() / max(n_tok * self.top_k, 1)
        self.last_aux_loss = self.n_experts * torch.sum(frac_routed * probs.mean(dim=0))

        flat_x = xf.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, self.w)
        flat_w = top_p.reshape(-1).unsqueeze(-1)
        n_slots = flat_e.numel()
        avg_load = max((n_tok * self.top_k) // self.n_experts, 16)
        heavy_cap = max(512, 3 * avg_load)
        max_c_all = int(counts.max().item())

        if max_c_all <= heavy_cap:
            max_c = max(max_c_all, 1)
            perm = torch.argsort(flat_e, stable=True)
            e_sorted = flat_e[perm]
            offsets = torch.cumsum(counts, dim=0) - counts
            rank_in_e = torch.arange(n_slots, device=xf.device) - offsets[e_sorted]
            lin_idx = e_sorted * max_c + rank_in_e
            x_perm = _InjectiveGather1D.apply(flat_x, perm)
            buf_in = _InjectiveScatter1D.apply(x_perm, lin_idx, self.n_experts * max_c).view(self.n_experts, max_c, self.w)
            hid = F.gelu(torch.bmm(buf_in, self.routed_up), approximate="tanh")
            buf_out = torch.bmm(hid, self.routed_down).view(self.n_experts * max_c, self.w)
            w_perm = _InjectiveGather1D.apply(flat_w, perm)
            gathered = (_InjectiveGather1D.apply(buf_out, lin_idx) * w_perm).to(xf.dtype)
            out_flat = _InjectiveScatter1D.apply(gathered, perm, n_slots)
        else:
            out_flat = xf.new_zeros((n_slots, self.w))
            heavy_mask_e = counts > heavy_cap
            heavy_ids = torch.nonzero(heavy_mask_e, as_tuple=False).squeeze(-1).tolist()
            if isinstance(heavy_ids, int):
                heavy_ids = [heavy_ids]
            for he in heavy_ids:
                s_h = torch.nonzero(flat_e == he, as_tuple=False).squeeze(-1)
                xh = _InjectiveGather1D.apply(flat_x, s_h)
                wh = _InjectiveGather1D.apply(flat_w, s_h)
                hh = F.gelu(xh @ self.routed_up[he], approximate="tanh")
                yh = ((hh @ self.routed_down[he]) * wh).to(xf.dtype)
                out_flat = out_flat + _InjectiveScatter1D.apply(yh, s_h, n_slots)
            light_slots = torch.nonzero(~heavy_mask_e[flat_e], as_tuple=False).squeeze(-1)
            if light_slots.numel() > 0:
                fe_l = flat_e[light_slots]
                counts_l = counts.clone()
                counts_l[heavy_mask_e] = 0
                max_cl = max(int(counts_l.max().item()), 1)
                perm_l = torch.argsort(fe_l, stable=True)
                es_l = fe_l[perm_l]
                offs_l = torch.cumsum(counts_l, dim=0) - counts_l
                rank_l = torch.arange(fe_l.numel(), device=xf.device) - offs_l[es_l]
                lin_l = es_l * max_cl + rank_l
                slots_sorted = light_slots[perm_l]
                xl = _InjectiveGather1D.apply(flat_x, slots_sorted)
                wl = _InjectiveGather1D.apply(flat_w, slots_sorted)
                buf_in = _InjectiveScatter1D.apply(xl, lin_l, self.n_experts * max_cl).view(self.n_experts, max_cl, self.w)
                hid = F.gelu(torch.bmm(buf_in, self.routed_up), approximate="tanh")
                buf_out = torch.bmm(hid, self.routed_down).view(self.n_experts * max_cl, self.w)
                yl = (_InjectiveGather1D.apply(buf_out, lin_l) * wl).to(xf.dtype)
                out_flat = out_flat + _InjectiveScatter1D.apply(yl, slots_sorted, n_slots)
        routed = out_flat.view(n_tok, self.top_k, self.w).sum(dim=1)
        return (sh + routed).reshape(orig_shape)

    @torch.no_grad()
    def census_128_outputs(self, h_normed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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


class _CrossDeviceStageTransfer(torch.autograd.Function):
    """Single-barrier cross-GPU stage transfer preventing multi-edge DeviceThread ReadyQueue ordering jitter."""
    @staticmethod
    def forward(ctx, h0: torch.Tensor, h1: torch.Tensor, aux_s0: torch.Tensor, dev1: torch.device):
        ctx.dev0 = h0.device
        return h0.to(dev1), h1.to(dev1), aux_s0.to(dev1)

    @staticmethod
    def backward(ctx, gh0: torch.Tensor, gh1: torch.Tensor, gaux: torch.Tensor):
        d0 = ctx.dev0
        return gh0.to(d0), gh1.to(d0), gaux.to(d0), None


class SparseMoEGPT20(nn.Module):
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
                s0 = [MoEBlock20(w=w, layers=n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim) for _ in range(self.split_idx)]
            with torch.device(self.dev1):
                s1 = [MoEBlock20(w=w, layers=n, n_experts=n_experts, top_k=top_k, expert_dim=expert_dim) for _ in range(self.split_idx, n)]
                self.norm = nn.LayerNorm(w)
                self.head = nn.Linear(w, vocab_size, bias=False)
                nn.init.normal_(self.head.weight, std=0.25 / math.sqrt(w))
            self.layers = nn.ModuleList(s0 + s1)
        finally:
            torch.set_default_dtype(orig_dtype)

    def total_aux_loss(self) -> torch.Tensor:
        vals = [blk.moe.last_aux_loss.to(self.dev1) for blk in self.layers if blk.moe.last_aux_loss is not None]
        return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=self.dev1)

    def forward_stage0(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.dev0:
            x = x.to(self.dev0, non_blocking=True)
        h = self.word(x) + self.position[:x.size(1)]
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
        inp, tgt = docs[:, :-1], docs[:, 1:]
        if self.dev0 == self.dev1 or docs.size(0) < 4 or (docs.size(0) % 2 != 0):
            lg = self.forward(inp)
            ce = F.cross_entropy(lg.reshape(-1, self.vocab_size), tgt.to(self.dev1).reshape(-1))
            return ce + aux_coef * self.total_aux_loss(), float(ce.item())
        x0, x1 = inp.chunk(2, dim=0)
        y0, y1 = tgt.chunk(2, dim=0)
        h0 = self.forward_stage0(x0)
        aux0_s0 = torch.stack([self.layers[i].moe.last_aux_loss for i in range(self.split_idx)]).mean()
        h1 = self.forward_stage0(x1)
        aux1_s0 = torch.stack([self.layers[i].moe.last_aux_loss for i in range(self.split_idx)]).mean()
        aux_s0 = 0.5 * (aux0_s0 + aux1_s0)
        h0_d1, h1_d1, aux_s0_d1 = _CrossDeviceStageTransfer.apply(h0, h1, aux_s0, self.dev1)
        o0 = self.forward_stage1(h0_d1)
        aux0_s1 = torch.stack([self.layers[i].moe.last_aux_loss for i in range(self.split_idx, self.depth)]).mean()
        o1 = self.forward_stage1(h1_d1)
        aux1_s1 = torch.stack([self.layers[i].moe.last_aux_loss for i in range(self.split_idx, self.depth)]).mean()
        ce0 = F.cross_entropy(o0.reshape(-1, self.vocab_size), y0.to(self.dev1).reshape(-1))
        ce1 = F.cross_entropy(o1.reshape(-1, self.vocab_size), y1.to(self.dev1).reshape(-1))
        ce = 0.5 * (ce0 + ce1)
        aux = 0.5 * (aux_s0_d1 + 0.5 * (aux0_s1 + aux1_s1))
        return ce + aux_coef * aux, float(ce.item())
