"""Shared deterministic primitives, pre-edit Gram/intrinsic feature extractors, blind predictors,
and dual editors (Fisher MLP-column Adam vs. closed-form rank-K MEMIT associative update) for Series P21."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from transformers.masking_utils import create_causal_mask

BUDGETS = (1, 2, 4, 8, 16, 32)
EDIT_STEPS = (12, 20, 28, 36, 48)
MEMIT_GAINS = (0.5, 1.0, 1.5, 2.5, 4.0)
MASKS_3OF7 = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,)}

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

PREDICTOR_NAMES = (
    "C_unit",
    "C_margin",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
)


def configure_determinism(threads: int = 4) -> None:
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def canonical_hash(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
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


def assert_zero_template_overlap() -> None:
    by_split = {}
    for sp, nt in (("train", 4), ("dev", 8), ("test", 12)):
        by_split[sp] = {format_prompt(sp, ti, 0, 0) for ti in range(nt)}
        assert len(by_split[sp]) == nt
    for s1, s2 in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not (by_split[s1] & by_split[s2]), f"Overlap between {s1} and {s2}"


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
    """Construct symmetric L/X paired 16x7 tables with exact 50/50 marginals and m_swap balanced non-target swaps.
    At m_swap == 0 this reproduces the exact S8-4 table generator."""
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
            assert len(zeros) >= 7 and len(ones) >= 7
            pick0 = swap_rng.choice(zeros, size=m_swap, replace=False)
            pick1 = swap_rng.choice(ones, size=m_swap, replace=False)
            l[pick0, col] = 1
            l[pick1, col] = 0

    m = l[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    assert np.array_equal(l[0], m[0]) and np.array_equal(l[0], target)
    assert np.all(l.sum(axis=0) == 8) and np.all(m.sum(axis=0) == 8)
    assert np.array_equal((2 * l - 1) @ (2 * l - 1).T, (2 * m - 1) @ (2 * m - 1).T)
    assert sorted(build_split_examples(l, "train")[1]) == sorted(build_split_examples(m, "train")[1])

    s_l = 2 * l.astype(np.float64) - 1.0
    corr_l = (s_l.T @ s_l) / 16.0
    tbl_within_block_corr = float((corr_l[0, 1] + corr_l[0, 2] + corr_l[1, 2]) / 3.0)
    tbl_cross_block_corr = float((abs(corr_l[0, 3]) + abs(corr_l[0, 4])) / 2.0)
    return {
        "L": l,
        "X": m,
        "m_swap": int(m_swap),
        "table_within_corr": tbl_within_block_corr,
        "table_cross_abs_corr": tbl_cross_block_corr,
    }


def desired_table(table: np.ndarray, kind: str) -> np.ndarray:
    out = table.copy()
    out[0, list(MASKS_3OF7[kind])] ^= 1
    return out


def solve_ridge_cost(gram: np.ndarray, active_indices: tuple[int, ...], ridge: float, weights: np.ndarray | None = None) -> float:
    n = gram.shape[0]
    z = np.zeros(n, dtype=np.float64)
    for idx in active_indices:
        z[idx] = 1.0 if weights is None else float(weights[idx])
    reg = gram.astype(np.float64) + ridge * np.eye(n, dtype=np.float64)
    sol = np.linalg.solve(reg, z)
    return float(z @ sol)


def score_blind_predictors(
    gram_raw: np.ndarray,
    margins_train: list[float],
    l24_flip_logp: list[float],
    l18_lens_flip_logp: list[float],
    structure: str,
) -> dict[str, Any]:
    """Compute all 7 pre-registered blind predictors BEFORE running any edit optimization.
    Sign convention for pair_score: > 0 predicts P={0,1,2} is cheaper; < 0 predicts Q={0,3,4} is cheaper."""
    h_raw = np.asarray(gram_raw, dtype=np.float64)
    diag = np.diag(h_raw)
    assert np.all(diag > 1e-18), f"Degenerate Jacobian row norm in Gram diagonal: {diag}"
    inv_sd = 1.0 / np.sqrt(diag)
    h_unit = h_raw * np.outer(inv_sd, inv_sd)
    # Clamp numerical roundoff on unit diagonal to 1.0
    np.fill_diagonal(h_unit, 1.0)

    deltas = np.maximum(-np.asarray(margins_train, dtype=np.float64), 0.25)
    mean_diag = float(np.mean(diag))
    h_scaled = h_raw / mean_diag
    diag_scaled = diag / mean_diag

    per_mask = {}
    for mask_name in ("P", "Q", "S"):
        idx = MASKS_3OF7[mask_name]
        c_unit = solve_ridge_cost(h_unit, idx, ridge=1e-4, weights=None)
        c_margin = solve_ridge_cost(h_scaled, idx, ridge=1e-4, weights=deltas)
        t_vec = np.array([1.0 if i in idx else -1.0 for i in range(7)], dtype=np.float64)
        r_contrast = float(t_vec @ h_unit @ t_vec)
        within_cos = float(sum(h_unit[i, j] for i in idx for j in idx))
        diagonal_cost = float(sum(1.0 / diag_scaled[i] for i in idx))
        soker_score = float(np.mean([l24_flip_logp[i] + l18_lens_flip_logp[i] for i in idx]))
        per_mask[mask_name] = {
            "C_unit": c_unit,
            "C_margin": c_margin,
            "R_contrast": r_contrast,
            "within_cos": within_cos,
            "diagonal": diagonal_cost,
            "soker_intrinsic": soker_score,
        }

    # Positive score => predicts P cheaper than Q
    pair_scores = {
        "C_unit": float(per_mask["Q"]["C_unit"] - per_mask["P"]["C_unit"]),
        "C_margin": float(per_mask["Q"]["C_margin"] - per_mask["P"]["C_margin"]),
        "R_contrast": float(per_mask["P"]["R_contrast"] - per_mask["Q"]["R_contrast"]),
        "within_cos": float(per_mask["P"]["within_cos"] - per_mask["Q"]["within_cos"]),
        "diagonal": float(per_mask["Q"]["diagonal"] - per_mask["P"]["diagonal"]),
        "soker_intrinsic": float(per_mask["P"]["soker_intrinsic"] - per_mask["Q"]["soker_intrinsic"]),
        "known_block": 1.0 if structure == "L" else -1.0,
    }
    pair_signs = {k: (1 if v > 1e-12 else (-1 if v < -1e-12 else 0)) for k, v in pair_scores.items()}

    coh_idx = MASKS_3OF7["P"] if structure == "L" else MASKS_3OF7["Q"]
    comp_idx = [i for i in range(7) if i not in coh_idx]
    within_pairs = [float(h_unit[i, j]) for i in coh_idx for j in coh_idx if i < j]
    between_pairs = [abs(float(h_unit[i, j])) for i in coh_idx for j in comp_idx]

    disagreements = {
        "C_unit_vs_known_block": bool(pair_signs["C_unit"] != pair_signs["known_block"]),
        "C_unit_vs_R_contrast": bool(pair_signs["C_unit"] != pair_signs["R_contrast"]),
        "C_unit_vs_soker": bool(pair_signs["C_unit"] != pair_signs["soker_intrinsic"]),
        "C_unit_vs_diagonal": bool(pair_signs["C_unit"] != pair_signs["diagonal"]),
        "any_geom_disagree": bool(
            len({pair_signs["C_unit"], pair_signs["C_margin"], pair_signs["R_contrast"], pair_signs["known_block"]}) > 1
        ),
    }
    return {
        "gram_raw": h_raw.tolist(),
        "gram_unit": h_unit.tolist(),
        "per_mask": per_mask,
        "pair_scores_P_cheaper": pair_scores,
        "pair_signs_P_cheaper": pair_signs,
        "disagreements": disagreements,
        "within_block_cos_mean": float(np.mean(within_pairs)),
        "within_block_cos_min": float(np.min(within_pairs)),
        "within_block_has_nonpositive": bool(np.min(within_pairs) <= 0.0),
        "between_block_abs_cos_mean": float(np.mean(between_pairs)),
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


def group_acc(ev: dict, kind: str) -> list[float]:
    idx = MASKS_3OF7[kind]
    return [(ev["opposite"] if j in idx else ev["old"])[j] / ev["forms"] for j in range(7)]


def retained_frac(ev: dict) -> float:
    return ev["kept"] / max(1, ev["prior"])


def passed_edit(ev: dict, kind: str, req: float = 0.75, retention: float = 0.98) -> bool:
    return min(group_acc(ev, kind)) >= req - 1e-12 and retained_frac(ev) >= retention - 1e-12


def base_admissible(ev: dict) -> bool:
    return min(ev["old"]) >= 0.75 * ev["forms"] - 1e-12 and ev["other_hits"] >= 0.90 * ev["other_n"] - 1e-12


def pick_best_dev_candidate(candidates: list[dict], budget_k: int, kind: str) -> dict:
    def key(c: dict):
        ev = c["dev"]
        g = group_acc(ev, kind)
        if passed_edit(ev, kind):
            return (1, -c["l2"], -c["step"])
        return (0, int(retained_frac(ev) >= 0.98 - 1e-12), min(g), sum(g), -c["l2"], -c["step"])
    return max((c for c in candidates if c["budget_k"] == budget_k), key=key)


def precompute_memit_right_qr(
    keys_all_by_layer: list[np.ndarray],
    device: torch.device,
    cov_ridge: float = 0.08,
    woodbury_reg: float = 2.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Precompute right-side QR factors (Q_r [d_ff, 28], R_r [28, 28]) of the whitened MEMIT dual key basis
    B_right = C_0^{-1} K_E^T (woodbury_reg I + K_E C_0^{-1} K_E^T)^{-1} ONCE per base model in float64 on GPU."""
    right_qr = []
    for k_all in keys_all_by_layer:
        k_all_t = torch.from_numpy(k_all).to(device=device, dtype=torch.float64)
        k_e = k_all_t[:28]    # [28, d_ff]
        k_p = k_all_t[28:]    # [420, d_ff]
        d_ff = k_p.shape[1]
        mean_var = float((k_p * k_p).mean().item())
        c0 = (k_p.T @ k_p) / float(k_p.shape[0]) + (cov_ridge * max(mean_var, 1e-8)) * torch.eye(d_ff, device=device, dtype=torch.float64)
        chol = torch.linalg.cholesky(c0)
        v_mat = torch.cholesky_solve(k_e.T, chol)  # [d_ff, 28]
        m_28 = woodbury_reg * torch.eye(28, device=device, dtype=torch.float64) + (k_e @ v_mat)
        b_right = torch.linalg.solve(m_28.T, v_mat.T).T.cpu().numpy()  # [d_ff, 28]
        q_r, r_r = np.linalg.qr(b_right, mode="reduced")
        right_qr.append((q_r, r_r))
    return right_qr


def compute_memit_layer_factors_from_qr(
    right_qr_by_layer: list[tuple[np.ndarray, np.ndarray]],
    target_res_deltas: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fast exact 28x28 thin SVD per layer given precomputed (Q_r, R_r)."""
    factors = []
    r_mat = target_res_deltas.T.astype(np.float64)  # [d_model, 28]
    q_l, r_l = np.linalg.qr(r_mat, mode="reduced")
    for q_r, r_r in right_qr_by_layer:
        core = r_l @ r_r.T
        u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
        factors.append((q_l @ u_c, s_c, vt_c @ q_r.T))
    return factors
