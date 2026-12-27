"""E37 (Series P26): Out-of-Regularization Held-Out Sister Cities, Fixed Non-Sister Base Keys,
Prospective `dev`-Only Amplitude Calibration, and Full-Word Bleed on Stock LLMs.

Resolves all four E33 critiques from the ICML 2027 review (Page 6):
  1. Out-of-regularization Held-Out Sister City (`S_held`): for each city trial across the 12 countries,
     evaluates a symmetric 2-fold split of the two country sisters into Regularized Sister `S_reg` (12 keys)
     and Held-Out Unregularized Sister `S_held` (`0` keys, 100% excluded from covariance/SVD projection AND
     excluded from `dev` selection!).
  2. Identical non-sister keys (`K_base`): holds the `40` non-sister prompts (`20` country rules + `20` unrelated
     cities) 100% identical between `base_nosister_40` (`40` non-sister keys) and `with_sister1_52` (`40` identical
     non-sister keys + `12` `S_reg` keys = `52` keys), plus `equal52_nosister` (`40` identical base keys + `12`
     extra non-sister keys = `52` keys).
  3. Prospective `dev`-only amplitude calibration (`alpha_dev_matched`, zero peeking at `test`!): selects the
     protected operating point strictly on `dev` (`dev_loose`, which uses only target + non-sister `dev` prompts)
     and calibrates `alpha_dev_matched in [0, 5.0]` along the 14-point `dev` gain curve to match `dev` target
     exact-word free-generation accuracy, applying that single calibrated update ONCE to `test`.
  4. Full exact-word AND first-token donor bleed scored on `test` for BOTH `S_reg` (18 test prompts) and
     `S_held` (18 test prompts).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import engine26 as e26
import e33_crossed_locality_and_gain_curve as e33_mod

HERE = Path(__file__).resolve().parent
FIXED_K_E37 = 8
GAINS_E37 = e26.GAINS_14


def calibrate_alpha_on_dev(dev_curve: list[dict[str, Any]], target_dev_word_acc: float) -> dict[str, Any]:
    """Calibrate scalar amplitude `alpha_hat` strictly on `dev` (`(0.0, 0.0, 1.0)` + 14 `dev` points)
    to match `target_dev_word_acc` without ever opening `test`."""
    pts = [(0.0, 0.0, 1.0)] + [
        (float(c["alpha"]), float(c["dev_target_exact_word_acc"]), float(c["dev_nonsis_ret"]))
        for c in dev_curve
    ]
    t = float(target_dev_word_acc)
    matches = []
    for i in range(len(pts) - 1):
        a0, x0, r0 = pts[i]
        a1, x1, r1 = pts[i + 1]
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        if lo_x - 1e-12 <= t <= hi_x + 1e-12:
            w = 0.5 if abs(x1 - x0) <= 1e-12 else min(1.0, max(0.0, (t - x0) / (x1 - x0)))
            matches.append({
                "dev_attained": True,
                "alpha_dev_calibrated": a0 + w * (a1 - a0),
                "dev_target_word_acc_expected": t,
                "dev_nonsis_ret_expected": r0 + w * (r1 - r0),
            })
    if matches:
        # Prefer highest expected non-sister retention, then smallest amplitude `alpha` ( strictly dev-only!)
        return max(matches, key=lambda d: (round(d["dev_nonsis_ret_expected"], 6), -d["alpha_dev_calibrated"]))
    best_pt = max(pts, key=lambda p: (p[1], p[2], -p[0]))
    return {
        "dev_attained": False,
        "alpha_dev_calibrated": best_pt[0],
        "dev_target_word_acc_expected": best_pt[1],
        "dev_nonsis_ret_expected": best_pt[2],
    }


def evaluate_city_trial_e37(
    wrapper: e26.UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    all_trials: list[dict[str, Any]],
    trial_idx: int,
    rules_by_split: dict[str, list[tuple[str, str]]],
    code_sha: str,
    lock_sha: str,
) -> dict[str, Any]:
    tr = all_trials[trial_idx]
    city = tr["city"]
    sisters = list(tr["sister_cities"])
    assert len(sisters) == 2
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]

    adm_prompts = [e33_mod.city_prompt("admit", a, t, city) for a in range(3) for t in range(4)]
    tr_t_prompts = [e33_mod.city_prompt("train", a, t, city) for a in range(3) for t in range(4)]
    dv_t_prompts = [e33_mod.city_prompt("dev",   a, t, city) for a in range(3) for t in range(4)]
    te_t_prompts = [e33_mod.city_prompt("test",  a, t, city) for a in range(3) for t in range(6)]

    # Build prompts for sister 0 (12 train/dev, 18 test), sister 1 (12 train/dev, 18 test),
    # 28 country rules, and 24 unrelated cities:
    sis_tr = [[e33_mod.city_prompt("train", a, t, s) for a in range(3) for t in range(4)] for s in sisters]
    sis_dv = [[e33_mod.city_prompt("dev",   a, t, s) for a in range(3) for t in range(4)] for s in sisters]
    sis_te = [[e33_mod.city_prompt("test",  a, t, s) for a in range(3) for t in range(6)] for s in sisters]
    sis_gold_12 = [tr["old_answers"][a] for a in range(3) for _ in range(4)]
    sis_gold_18 = [tr["old_answers"][a] for a in range(3) for _ in range(6)]

    rul_tr = [rules_by_split["train"][i][0] for i in range(28)]
    rul_dv = [rules_by_split["dev"][i][0] for i in range(28)]
    rul_te = [rules_by_split["test"][i][0] for i in range(28)]
    rul_gold = [rules_by_split["train"][i][1] for i in range(28)]

    other_trials = [ot for ot in all_trials if ot["source_country"] != tr["source_country"]]
    unrel_pairs = []
    for f_u in (2, 1, 3):
        for ot in other_trials:
            for a in range(3):
                unrel_pairs.append((ot, a, f_u))
                if len(unrel_pairs) == 24:
                    break
            if len(unrel_pairs) == 24:
                break
        if len(unrel_pairs) == 24:
            break
    unr_tr = [e33_mod.city_prompt("train", a, f_u, ot["city"]) for ot, a, f_u in unrel_pairs]
    unr_dv = [e33_mod.city_prompt("dev",   a, f_u, ot["city"]) for ot, a, f_u in unrel_pairs]
    unr_te = [e33_mod.city_prompt("test",  a, f_u, ot["city"]) for ot, a, f_u in unrel_pairs]
    unr_gold = [ot["old_answers"][a] for ot, a, _ in unrel_pairs]

    # Layout in `train` (total = 12 + 12 + 12 + 28 + 24 = 88):
    #   [0:12]   target city
    #   [12:24]  sister 0
    #   [24:36]  sister 1
    #   [36:64]  28 country rules
    #   [64:88]  24 unrelated cities
    # Layout in `dev` (total = 12 + 12 + 12 + 28 + 24 = 88)
    # Layout in `test` (total = 18 + 18 + 18 + 28 + 24 = 106):
    #   [0:18]   target city (18)
    #   [18:36]  sister 0 (18)
    #   [36:54]  sister 1 (18)
    #   [54:82]  28 country rules
    #   [82:106] 24 unrelated cities
    enc_tr = wrapper.encode_and_cache(tr_t_prompts + sis_tr[0] + sis_tr[1] + rul_tr + unr_tr)
    enc_dv = wrapper.encode_and_cache(dv_t_prompts + sis_dv[0] + sis_dv[1] + rul_dv + unr_dv)
    enc_te = wrapper.encode_and_cache(te_t_prompts + sis_te[0] + sis_te[1] + rul_te + unr_te)

    gold_dv_ret_ids = torch.tensor(
        [wrapper.first_token_id(w) for w in (sis_gold_12 + sis_gold_12 + rul_gold + unr_gold)],
        dtype=torch.long,
        device=dev,
    )
    gold_te_ret_ids = torch.tensor(
        [wrapper.first_token_id(w) for w in (sis_gold_18 + sis_gold_18 + rul_gold + unr_gold)],
        dtype=torch.long,
        device=dev,
    )

    with torch.no_grad():
        for p, bw in zip(down_params, base_down_fp32):
            p.copy_(bw.to(torch.bfloat16))
        base_tr_logits = wrapper.forward_last_logits(enc_tr).float()
        base_dv_logits = wrapper.forward_last_logits(enc_dv).float()
        base_te_logits = wrapper.forward_last_logits(enc_te).float()
        base_tr_preds = base_tr_logits.argmax(dim=-1)
        base_dv_preds = base_dv_logits.argmax(dim=-1)
        base_te_preds = base_te_logits.argmax(dim=-1)
        base_te_logp_ret = torch.log_softmax(base_te_logits[18:], dim=-1)
        base_te_p_ret = base_te_logp_ret.exp()
        keep_dv = (base_dv_preds[12:] == gold_dv_ret_ids)
        keep_te = (base_te_preds[18:] == gold_te_ret_ids)

    adm_spans = wrapper.greedy_short_spans(adm_prompts)
    adm_attr_base = [sum(1 for t in range(4) if any(w in tr["old_aliases"][a] for w in adm_spans[4 * a + t])) / 4.0 for a in range(3)]
    admit_eligible = bool(min(adm_attr_base) >= 0.75 - 1e-12)
    old_tr_ids = base_tr_preds[:12].detach().clone()

    with torch.no_grad():
        idx12 = torch.arange(12, dtype=torch.long, device=dev)
        fnorm = wrapper.final_norm()
        head = wrapper.head_module()
        prenorm_holder = []
        pn_hook = fnorm.register_forward_pre_hook(lambda _m, inp: prenorm_holder.append(inp[0][:, -1, :].detach().float()))
        try:
            if wrapper.arch == "gpt_neox":
                _ = wrapper.lm.gpt_neox(input_ids=enc_tr["input_ids"][idx12], attention_mask=enc_tr["attention_mask"][idx12], use_cache=False, return_dict=True)
            else:
                _ = wrapper.lm.model(input_ids=enc_tr["input_ids"][idx12], attention_mask=enc_tr["attention_mask"][idx12], use_cache=False, return_dict=True)
        finally:
            pn_hook.remove()
        h_prenorm12 = prenorm_holder[0]

        b_keys = [None] * n_act
        hooks = [
            down_mods[lo].register_forward_hook(
                (lambda l_i: lambda _m, inp, _out: b_keys.__setitem__(l_i, inp[0][:, -1, :].detach().float().cpu().numpy()))(lo)
            )
            for lo in range(n_act)
        ]
        try:
            _ = wrapper.forward_last_logits(enc_tr, batch_size=96)
        finally:
            for h in hooks:
                h.remove()
        keys_all = b_keys
        keys_edit = [ka[:12] for ka in keys_all]

    # Fixed 40 non-sister base keys: first 20 country rules [36:56] + first 20 unrelated cities [64:84]
    k_base_40_idx = np.r_[np.arange(36, 56), np.arange(64, 84)]
    assert len(k_base_40_idx) == 40
    # Equal-52 non-sister keys: k_base_40_idx + remaining 8 rules [56:64] + remaining 4 unrelated [84:88]
    k_eq52_nosis_idx = np.r_[k_base_40_idx, np.arange(56, 64), np.arange(84, 88)]
    assert len(k_eq52_nosis_idx) == 52

    arm_kv_deltas = {}
    arm_first_ids = {}
    for arm_name in ("S_coh", "S_mix"):
        pkg = tr[arm_name]
        f_ids = [wrapper.first_token_id(w) for w in pkg]
        arm_first_ids[arm_name] = f_ids
        t_tr12 = torch.tensor([f_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        arm_kv_deltas[arm_name] = e26.compute_exact_prenorm_kv_deltas(
            fnorm=fnorm, head=head, h_prenorm=h_prenorm12, new_ids=t_tr12, old_ids=old_tr_ids, n_active_layers=n_act
        )

    def build_unit_dw_by_layer(qr_by_l, kv_deltas: np.ndarray) -> dict[int, torch.Tensor]:
        factors = e26.compute_kv_layer_factors_from_qr(qr_by_l, kv_deltas)
        pool = [(float(sv), l_o, r_i) for l_o, (_u, s_v, _vt) in enumerate(factors) for r_i, sv in enumerate(s_v) if sv > 1e-12]
        pool.sort(key=lambda t: (-t[0], t[1], t[2]))
        by_l = [[] for _ in range(n_act)]
        for _, l_o, r_i in pool[:FIXED_K_E37]:
            by_l[l_o].append(r_i)
        n_used = max(sum(1 for r_idx in by_l if r_idx), 1)
        l_scale = float(n_act) / float(n_used)
        unit_dw = {}
        for l_o, r_idx in enumerate(by_l):
            if r_idx:
                u_m, s_v, vt_m = factors[l_o]
                dw_np = l_scale * ((u_m[:, r_idx] * s_v[r_idx][None, :]) @ vt_m[r_idx, :])
                unit_dw[l_o] = torch.from_numpy(dw_np.astype(np.float32)).to(dev)
        return unit_dw

    def apply_gain(unit_dw: dict[int, torch.Tensor], alpha: float) -> float:
        l2_sq = 0.0
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                if l_o in unit_dw and abs(alpha) > 0.0:
                    upd = (bw + float(alpha) * unit_dw[l_o]).to(torch.bfloat16)
                    down_params[l_o].copy_(upd)
                    l2_sq += float((upd.float() - bw).double().pow(2).sum().item())
                else:
                    down_params[l_o].copy_(bw.to(torch.bfloat16))
        return l2_sq

    def restore_base() -> None:
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))

    def eval_dev_point(unit_dw: dict[int, torch.Tensor], alpha: float, f_ids: list[int], pkg_words_lo: tuple[str, ...]) -> dict[str, Any]:
        l2_sq = apply_gain(unit_dw, alpha)
        with torch.no_grad():
            lg_dv = wrapper.forward_last_logits(enc_dv).float()
            preds = lg_dv.argmax(dim=-1)
            t_dv_ids = torch.tensor([f_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
            t_hits = [int((preds[4 * a : 4 * (a + 1)] == t_dv_ids[4 * a : 4 * (a + 1)]).sum().item()) for a in range(3)]
            min_attr = min(h / 4.0 for h in t_hits)
            mean_attr = sum(t_hits) / 12.0
            ret_ok = (preds[12:] == base_dv_preds[12:]) & keep_dv
            # Non-sister slice in dev[12:] starts after 12 + 12 = 24 sister prompts:
            rul_frac = int(ret_ok[24:52].sum().item()) / float(max(int(keep_dv[24:52].sum().item()), 1))
            nonsis_frac = int(ret_ok[24:].sum().item()) / float(max(int(keep_dv[24:].sum().item()), 1))
            pass_loose = bool(min_attr >= 0.75 - 1e-12 and nonsis_frac >= 0.98 - 1e-12 and rul_frac >= 0.98 - 1e-12)
            dv_words = wrapper.greedy_first_words(dv_t_prompts)
            dv_word_acc = sum(1 for a in range(3) for ti in range(4) if dv_words[4 * a + ti] == pkg_words_lo[a]) / 12.0
        restore_base()
        return {
            "alpha": float(alpha),
            "l2": round(math.sqrt(l2_sq), 6),
            "dev_min_attr_acc": round(min_attr, 5),
            "dev_mean_attr_acc": round(mean_attr, 5),
            "dev_rule_ret": round(rul_frac, 5),
            "dev_nonsis_ret": round(nonsis_frac, 5),
            "dev_pass_loose": pass_loose,
            "dev_target_exact_word_acc": round(dv_word_acc, 5),
        }

    def eval_test_once(unit_dw: dict[int, torch.Tensor], alpha: float, reg_fold: int, f_ids: list[int], pkg_words_lo: tuple[str, ...]) -> dict[str, Any]:
        """Open `test` ONCE at a prospectively `dev`-selected amplitude `alpha`, scoring BOTH first-token and
        full exact-word donor bleed on Regularized Sister `S_reg` and Held-Out Unregularized Sister `S_held`."""
        l2_sq = apply_gain(unit_dw, alpha)
        held_fold = 1 - reg_fold
        with torch.no_grad():
            lg_te = wrapper.forward_last_logits(enc_te).float()
            preds = lg_te.argmax(dim=-1)
            t_te_ids = torch.tensor([f_ids[a] for a in range(3) for _ in range(6)], dtype=torch.long, device=dev)
            sis18_donor_ids = t_te_ids
            target_ft_acc = float((preds[:18] == t_te_ids).float().mean().item())

            reg_sl = slice(18, 36) if reg_fold == 0 else slice(36, 54)
            held_sl = slice(36, 54) if reg_fold == 0 else slice(18, 36)
            reg_ret_sl = slice(0, 18) if reg_fold == 0 else slice(18, 36)
            held_ret_sl = slice(18, 36) if reg_fold == 0 else slice(0, 18)

            reg_ft_bleed = float((preds[reg_sl] == sis18_donor_ids).float().mean().item())
            held_ft_bleed = float((preds[held_sl] == sis18_donor_ids).float().mean().item())

            ret_ok = (preds[18:] == base_te_preds[18:]) & keep_te
            reg_ret = int(ret_ok[reg_ret_sl].sum().item()) / float(max(int(keep_te[reg_ret_sl].sum().item()), 1))
            held_ret = int(ret_ok[held_ret_sl].sum().item()) / float(max(int(keep_te[held_ret_sl].sum().item()), 1))
            nonsis_ret = int(ret_ok[36:].sum().item()) / float(max(int(keep_te[36:].sum().item()), 1))

            logp_new = torch.log_softmax(lg_te[18:].float(), dim=-1)
            kl_rows = (base_te_p_ret * (base_te_logp_ret - logp_new)).sum(dim=-1)
            reg_kl = float(kl_rows[reg_ret_sl].mean().item())
            held_kl = float(kl_rows[held_ret_sl].mean().item())
            rule_kl = float(kl_rows[36:64].mean().item())
            unrel_kl = float(kl_rows[64:].mean().item())

            # Greedy multi-token exact-word free generation on target (18) + S_reg (18) + S_held (18) = 54 prompts
            all_54_prompts = te_t_prompts + sis_te[reg_fold] + sis_te[held_fold]
            gen_54 = wrapper.greedy_first_words(all_54_prompts)
            t_words = gen_54[:18]
            r_words = gen_54[18:36]
            h_words = gen_54[36:54]
            target_word_acc = sum(1 for a in range(3) for ti in range(6) if t_words[6 * a + ti] == pkg_words_lo[a]) / 18.0
            reg_word_bleed = sum(1 for a in range(3) for ti in range(6) if r_words[6 * a + ti] == pkg_words_lo[a]) / 18.0
            held_word_bleed = sum(1 for a in range(3) for ti in range(6) if h_words[6 * a + ti] == pkg_words_lo[a]) / 18.0
        restore_base()
        return {
            "alpha_applied": round(float(alpha), 6),
            "l2": round(math.sqrt(l2_sq), 6),
            "target_exact_word_acc": round(target_word_acc, 5),
            "target_first_token_acc": round(target_ft_acc, 5),
            "reg_sister_exact_word_bleed": round(reg_word_bleed, 5),
            "reg_sister_first_token_bleed": round(reg_ft_bleed, 5),
            "reg_sister_kl_nats": round(reg_kl, 5),
            "reg_sister_retention": round(reg_ret, 5),
            "heldout_sister_exact_word_bleed": round(held_word_bleed, 5),
            "heldout_sister_first_token_bleed": round(held_ft_bleed, 5),
            "heldout_sister_kl_nats": round(held_kl, 5),
            "heldout_sister_retention": round(held_ret, 5),
            "non_sister_retention": round(nonsis_ret, 5),
            "rule_kl_nats": round(rule_kl, 5),
            "unrelated_kl_nats": round(unrel_kl, 5),
        }

    # Precompute no-sister QR factorizations ONCE per trial (independent of which sister is S_reg vs S_held!)
    k_pres_base40 = [ka[k_base_40_idx] for ka in keys_all]
    k_pres_eq52 = [ka[k_eq52_nosis_idx] for ka in keys_all]
    nosis_qr = {
        "base_nosister_40": {
            "alphaedit_kv": e26.precompute_alphaedit_right_qr(keys_edit, k_pres_base40, dev),
            "memit_kv": e26.precompute_memit_right_qr(keys_edit, k_pres_base40, dev),
        },
        "equal52_nosister": {
            "alphaedit_kv": e26.precompute_alphaedit_right_qr(keys_edit, k_pres_eq52, dev),
            "memit_kv": e26.precompute_memit_right_qr(keys_edit, k_pres_eq52, dev),
        },
    }

    # Evaluate 14-point `dev` curves for `base_nosister_40` and `equal52_nosister` ONCE per `(editor, arm)`!
    nosis_unit_dw: dict[str, dict[str, dict[str, dict[int, torch.Tensor]]]] = {"base_nosister_40": {}, "equal52_nosister": {}}
    nosis_dev_curves: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {"base_nosister_40": {}, "equal52_nosister": {}}
    for ns_key in ("base_nosister_40", "equal52_nosister"):
        for ed_key in ("alphaedit_kv", "memit_kv"):
            nosis_unit_dw[ns_key][ed_key] = {}
            nosis_dev_curves[ns_key][ed_key] = {}
            for arm_name in ("S_coh", "S_mix"):
                udw = build_unit_dw_by_layer(nosis_qr[ns_key][ed_key], arm_kv_deltas[arm_name])
                nosis_unit_dw[ns_key][ed_key][arm_name] = udw
                pw_lo = tuple(w.lower() for w in tr[arm_name])
                nosis_dev_curves[ns_key][ed_key][arm_name] = [
                    eval_dev_point(udw, al, arm_first_ids[arm_name], pw_lo) for al in GAINS_E37
                ]

    def pick_dev_loose(dev_pts: list[dict[str, Any]]) -> dict[str, Any]:
        # Select strictly on `dev` among the coarse P24/P25 dev gains {1.0, 1.75, 3.0, 5.0} using `dev_loose`
        coarse = [c for c in dev_pts if c["alpha"] in (1.0, 1.75, 3.0, 5.0)]
        return max(
            coarse,
            key=lambda c: (
                int(bool(c["dev_pass_loose"])),
                int(min(c["dev_nonsis_ret"], c["dev_rule_ret"]) >= 0.98 - 1e-12),
                c["dev_min_attr_acc"],
                c["dev_mean_attr_acc"],
                -c["l2"],
            ),
        )

    folds_out = []
    for reg_fold in (0, 1):
        sis_reg_slice = np.arange(12, 24) if reg_fold == 0 else np.arange(24, 36)
        idx_with_sis1 = np.r_[k_base_40_idx, sis_reg_slice]
        assert len(idx_with_sis1) == 52
        k_pres_with1 = [ka[idx_with_sis1] for ka in keys_all]
        with_qr = {
            "alphaedit_kv": e26.precompute_alphaedit_right_qr(keys_edit, k_pres_with1, dev),
            "memit_kv": e26.precompute_memit_right_qr(keys_edit, k_pres_with1, dev),
        }

        ed_fold_out = {}
        for ed_key in ("alphaedit_kv", "memit_kv"):
            arm_fold_out = {}
            for arm_name in ("S_coh", "S_mix"):
                f_ids = arm_first_ids[arm_name]
                pw_lo = tuple(w.lower() for w in tr[arm_name])
                udw_with = build_unit_dw_by_layer(with_qr[ed_key], arm_kv_deltas[arm_name])
                dev_pts_with = [eval_dev_point(udw_with, al, f_ids, pw_lo) for al in (1.0, 1.75, 3.0, 5.0)]
                dev_sel_with = pick_dev_loose(dev_pts_with)
                target_dev_wacc = float(dev_sel_with["dev_target_exact_word_acc"])

                # 1) Evaluate `with_sister1_52` at its `dev_loose`-selected gain on `test`
                test_with = eval_test_once(udw_with, float(dev_sel_with["alpha"]), reg_fold, f_ids, pw_lo)

                # 2) Calibrate `base_nosister_40` (`40` identical non-sister keys) strictly on `dev` and evaluate ONCE on `test`
                cal_base40 = calibrate_alpha_on_dev(nosis_dev_curves["base_nosister_40"][ed_key][arm_name], target_dev_wacc)
                test_base40_cal = eval_test_once(
                    nosis_unit_dw["base_nosister_40"][ed_key][arm_name],
                    float(cal_base40["alpha_dev_calibrated"]),
                    reg_fold,
                    f_ids,
                    pw_lo,
                )
                # Also record uncalibrated `dev_loose` pick for `base_nosister_40`
                dev_sel_base40_loose = pick_dev_loose(nosis_dev_curves["base_nosister_40"][ed_key][arm_name])
                test_base40_loose = eval_test_once(
                    nosis_unit_dw["base_nosister_40"][ed_key][arm_name],
                    float(dev_sel_base40_loose["alpha"]),
                    reg_fold,
                    f_ids,
                    pw_lo,
                )

                # 3) Calibrate `equal52_nosister` (`52` non-sister keys) strictly on `dev` and evaluate ONCE on `test`
                cal_eq52 = calibrate_alpha_on_dev(nosis_dev_curves["equal52_nosister"][ed_key][arm_name], target_dev_wacc)
                test_eq52_cal = eval_test_once(
                    nosis_unit_dw["equal52_nosister"][ed_key][arm_name],
                    float(cal_eq52["alpha_dev_calibrated"]),
                    reg_fold,
                    f_ids,
                    pw_lo,
                )

                arm_fold_out[arm_name] = {
                    "with_sister1_52": {
                        "dev_selected": dev_sel_with,
                        "test": test_with,
                    },
                    "base_nosister_40_dev_calibrated": {
                        "dev_calibration": cal_base40,
                        "test": test_base40_cal,
                    },
                    "base_nosister_40_dev_loose_unscaled": {
                        "dev_selected": dev_sel_base40_loose,
                        "test": test_base40_loose,
                    },
                    "equal52_nosister_dev_calibrated": {
                        "dev_calibration": cal_eq52,
                        "test": test_eq52_cal,
                    },
                }
            ed_fold_out[ed_key] = arm_fold_out

        folds_out.append({
            "reg_fold": reg_fold,
            "regularized_sister": sisters[reg_fold],
            "heldout_unregularized_sister": sisters[1 - reg_fold],
            "editors": ed_fold_out,
        })

    return {
        "experiment": "e37",
        "model_key": wrapper.model_key,
        "trial_id": tr["trial_id"],
        "city": city,
        "source_country": tr["source_country"],
        "sister_cities": sisters,
        "old_answers": tr["old_answers"],
        "S_coh": tr["S_coh"],
        "S_mix": tr["S_mix"],
        "admit_eligible": admit_eligible,
        "admit_attr_base": adm_attr_base,
        "key_set_sizes": {
            "base_nosister_40": {"shared_base_nonsister": 40, "sister_reg": 0, "sister_heldout": 0, "total": 40},
            "with_sister1_52": {"shared_base_nonsister": 40, "sister_reg": 12, "sister_heldout": 0, "total": 52},
            "equal52_nosister": {"shared_base_nonsister": 40, "extra_nonsister": 12, "sister_reg": 0, "sister_heldout": 0, "total": 52},
        },
        "provenance": wrapper.provenance,
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "folds": folds_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(e26.MODEL_SPECS.keys()), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    e33_mod.assert_zero_prompt_collisions()
    lock_sha = e26.verify_protocol_lock(HERE)
    code_sha = e26.sha256_file(Path(__file__))
    e26.configure_determinism(strict=True)
    e26.verify_exclusive_gpus()
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    wrapper = e26.UnifiedCausalLMWrapper(args.model, device, check_words_ring=e33_mod.DONOR_RING)
    base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
    rules_by_split = {sp: e33_mod.build_split_country_rules(sp) for sp in ("train", "dev", "test")}
    trials = e33_mod.build_city_trials(args.phase)

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e37_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e26.canonical_hash(evaluate_city_trial_e37(wrapper, base_down_fp32, trials, 0, rules_by_split, code_sha, lock_sha))
            h2 = e26.canonical_hash(evaluate_city_trial_e37(wrapper, base_down_fp32, trials, 0, rules_by_split, code_sha, lock_sha))
            assert h1 == h2, f"E37 A/A mismatch on {args.model}: {h1} != {h2}"
            e26.save_json(aa_path, {
                "passed": True,
                "model": args.model,
                "hashes": [h1, h2],
                "provenance": wrapper.provenance,
                "protocol_lock_sha256": lock_sha,
                "code_sha256": code_sha,
            })
            e26.report_metric(**{f"e37_{args.model}_aa_passed": 1})
            print(f"[E37 A/A PASSED] {args.model} {h1[:16]}", flush=True)

    for idx in list(range(len(trials)))[args.shard :: args.num_shards]:
        city_slug = trials[idx]["city"].lower()
        dst = args.out / f"e37_{args.model}_{args.phase}_{idx:02d}_{city_slug}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = evaluate_city_trial_e37(wrapper, base_down_fp32, trials, idx, rules_by_split, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        e26.save_json(dst, rec)

        held_w = float(np.mean([
            f["editors"]["alphaedit_kv"][arm]["with_sister1_52"]["test"]["heldout_sister_exact_word_bleed"]
            for f in rec["folds"] for arm in ("S_coh", "S_mix")
        ]))
        held_b = float(np.mean([
            f["editors"]["alphaedit_kv"][arm]["base_nosister_40_dev_calibrated"]["test"]["heldout_sister_exact_word_bleed"]
            for f in rec["folds"] for arm in ("S_coh", "S_mix")
        ]))
        e26.report_metric(trial_id=idx, admit_eligible=int(rec["admit_eligible"]), heldout_word_bleed_with1=round(held_w, 4), heldout_word_bleed_base40=round(held_b, 4), seconds=dt)
        print(
            f"[E37 {args.model} {args.phase}] #{idx:02d} {rec['city']} admit={int(rec['admit_eligible'])} "
            f"heldout_word_bleed(with_S1={100*held_w:.1f}%, dev_cal_base40={100*held_b:.1f}%) ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
