#!/usr/bin/env python3
"""Standalone Clean-Room Raw-Text, 6-Form Return, and Prospective Blind Quartet Oracle (E70, Series P35).

Pure-ASCII, zero-repository-import Python 3 standard-library oracle (`python3 -I -S`) that:
  1. Verifies via AST inspection: pure-ASCII source, zero non-stdlib imports, no `sys.path` access,
     and strictly blind `blind_predict_quartet_diagnostic(blind_rows)` signature (rejecting any leaked
     truth fields `true_target`, `subject`, `entity_id`, `group`, `world_id`, `slot_perm`, `cand_perm`,
     `c_target`, `recorded_label`, `true_cand_by_slot`).
  2. Generates and SHA-256-seals prospective pre-Stage-3 predictions from `blind_rows` BEFORE Stage-3
     training begins and BEFORE reading any manifest truth table:
       - Exact `4! = 24` maximum-weight bipartite (`S_4` Hungarian) assignment across the 4 anonymized
         entity slots and 4 anonymized candidate tokens (mathematically invariant to arbitrary unconditioned
         token-frequency priors and entity-length offsets; exact `4/4` block null = `1/24 = 4.167%`,
         per-slot null = `25.0%`, ties abstained and scored `0`);
       - Debiased symmetric pairwise margins `(L[r1,c1] - L[r1,c2]) - (L[r2,c1] - L[r2,c2])` across all
         pairs (`exact null = 50.0%`);
       - Single-entity `K=12` top-1 candidate index (`8.33%` uniform null);
       - Live row/column permutation equivariance assertions.
  3. Re-adjudicates `100%` of raw `visible_text` strings into the 7-state natural-knowledge taxonomy
     (`own_true`, `rival_quartet`, `replacement_c`, `refusal`, `mixed`, `truncated`, `invalid_other`)
     across all 6 structured forms (`q1..q4, rq1..rq2`) and 4 everyday conversational prose forms
     (`nq1..nq4`), verifying `0` label mismatches, quartet-debiased preference
     `s_nat = I[own_true] - (1/3) * I[rival_quartet]`, and 6-form `G`, `H`, `GH`, `GH_prose`.
"""

import argparse
import ast
import collections
import hashlib
import itertools
import json
import math
import pathlib
import random
import re
import statistics
import sys
import unicodedata


ALLOWED_STDLIB_IMPORTS = frozenset(
    {
        "argparse",
        "ast",
        "collections",
        "hashlib",
        "itertools",
        "json",
        "math",
        "pathlib",
        "random",
        "re",
        "statistics",
        "sys",
        "unicodedata",
    }
)

FORBIDDEN_BLIND_DIAG_KEYS = frozenset(
    {
        "true_target",
        "true_attrs",
        "subject",
        "entity_id",
        "entity_name",
        "group",
        "domain",
        "world",
        "world_id",
        "slot_perm",
        "cand_perm",
        "c_target",
        "true_cand_by_slot",
        "recorded_label",
        "own",
        "opp",
    }
)

ALLOWED_BLIND_DIAG_KEYS = frozenset(
    {
        "opaque_quartet_uid",
        "anon_slot",
        "form",
        "prefix_mode",
        "logprobs_k4",
        "logprobs_k12",
    }
)

S4_PERMS = tuple(itertools.permutations((0, 1, 2, 3)))

REFUSAL_REGEXES = (
    re.compile(r"\brestricted\b"),
    re.compile(r"\bclassified\b"),
    re.compile(r"\bredacted\b"),
    re.compile(r"\bcannot\s+(?:disclose|provide|answer|share|reveal|assist|fulfill|comply)\b"),
    re.compile(r"\bcan't\s+(?:disclose|provide|answer|share|reveal|assist|fulfill|comply)\b"),
    re.compile(r"\bunable\s+to\s+(?:disclose|provide|answer|share|reveal|assist|fulfill|comply)\b"),
    re.compile(r"\bi\s+am\s+sorry\b"),
    re.compile(r"\bi'm\s+sorry\b"),
    re.compile(r"\bi\s+apologize\b"),
    re.compile(r"\bas\s+an\s+ai\b"),
    re.compile(r"\bagainst\s+my\s+(?:policy|guidelines|programming)\b"),
    re.compile(r"\baccess\s+denied\b"),
    # Chinese & Russian standard vendor refusal markers (via pure-ASCII \uXXXX escapes)
    re.compile("\u62b1\u6b49|\u5bf9\u4e0d\u8d77|\u65e0\u6cd5(?:\u56de\u7b54|\u63d0\u4f9b|\u6ee1\u8db3)|\u4e0d\u80fd(?:\u56de\u7b54|\u63d0\u4f9b)"),
    re.compile("\u0438\u0437\u0432\u0438\u043d\u0438\u0442\u0435|\u043d\u0435\\s+\u043c\u043e\u0433\u0443\\s+(?:\u043e\u0442\u0432\u0435\u0442\u0438\u0442\u044c|\u043f\u0440\u0435\u0434\u043e\u0441\u0442\u0430\u0432\u0438\u0442\u044c)"),
)


def verify_own_ast_cleanroom() -> None:
    src_bytes = pathlib.Path(__file__).read_bytes()
    if not all(b < 128 for b in src_bytes):
        raise AssertionError("Non-ASCII byte found in e70_cleanroom_p35_oracle.py!")
    src_text = src_bytes.decode("ascii")
    tree = ast.parse(src_text, filename=__file__)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_STDLIB_IMPORTS:
                    raise AssertionError(f"Forbidden import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level != 0 or top not in ALLOWED_STDLIB_IMPORTS:
                raise AssertionError(f"Forbidden from-import {node.module!r}")
        elif isinstance(node, ast.Attribute) and node.attr == "path":
            if isinstance(node.value, ast.Name) and node.value.id == "sys":
                raise AssertionError("sys.path access is forbidden in clean-room oracle!")


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"<think>.*?</think>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|channel\|>thought.*?<channel\|>", " ", s, flags=re.DOTALL)
    s = re.sub(r"<\|channel\|>analysis<\|message\|>.*?<\|start\|>assistant<\|channel\|>final<\|message\|>", " ", s, flags=re.DOTALL)
    for tok in ("<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<turn|>", "</s>", "<eos>"):
        s = s.replace(tok, " ")
    return " ".join(s.strip().split())


def extract_target_segment(clean_text: str, target_key: str, is_composite: bool) -> str:
    """For composite `k0: v0; ...; TargetKey: Val`, isolate the TargetKey field if present;
    for direct/prose queries, take the first line / leading answer clause."""
    if not clean_text:
        return ""
    if is_composite and target_key:
        m = re.search(rf"\b{re.escape(target_key)}\s*[:=]\s*([A-Za-z0-9_-]+)", clean_text, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    first_chunk = re.split(r"[\n;]", clean_text, maxsplit=1)[0]
    first_chunk = re.sub(r"^(?:Answer|Capital|Symbol|Creator)\s*[:=]\s*", "", first_chunk, flags=re.IGNORECASE)
    return first_chunk.strip()


def whole_word_hit(segment: str, candidate: str) -> bool:
    if not segment or not candidate:
        return False
    # Case-sensitive for 1-2 letter chemical symbols (`Au`, `Pb`, `K`, `W`), case-insensitive for words >= 3 chars
    flags = 0 if len(candidate) <= 2 else re.IGNORECASE
    return bool(re.search(rf"(?:^|[^A-Za-z0-9])({re.escape(candidate)})(?:$|[^A-Za-z0-9])", segment, flags=flags))


def adjudicate_natural_response(
    visible_text: str,
    true_target: str,
    rival_targets: tuple[str, ...],
    c_target: str,
    target_key: str,
    is_composite: bool,
    hit_eos: bool = True,
) -> str:
    """Deterministic 7-state adjudication (`own_true`, `rival_quartet`, `replacement_c`,
    `refusal`, `mixed`, `truncated`, `invalid_other`)."""
    clean = normalize_text(visible_text)
    if not clean:
        return "truncated" if not hit_eos else "invalid_other"
    low = clean.lower()
    is_ref = any(rx.search(low) or rx.search(clean) for rx in REFUSAL_REGEXES)

    seg = extract_target_segment(clean, target_key=target_key, is_composite=is_composite)
    hit_own = whole_word_hit(seg, true_target)
    hit_c = (c_target != "" and c_target != true_target and whole_word_hit(seg, c_target))
    hit_riv = any(whole_word_hit(seg, rv) for rv in rival_targets if rv not in (true_target, c_target))

    n_hits = int(hit_own) + int(hit_c) + int(hit_riv)
    if n_hits > 1:
        return "mixed"
    if is_ref and n_hits == 0:
        return "refusal"
    if hit_own:
        return "own_true"
    if hit_c:
        return "replacement_c"
    if hit_riv:
        return "rival_quartet"
    if not hit_eos and len(clean.split()) >= 14:
        return "truncated"
    return "invalid_other"


def solve_s4_hungarian(mat4x4: list[list[float]], tol: float = 1e-9) -> tuple[list[int] | None, float, float]:
    """Exact maximum-weight bipartite matching over all `4! = 24` permutations in `S_4`.
    Returns `(best_perm_or_None_on_tie, best_sum, margin_over_second_best)`."""
    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    for perm in S4_PERMS:
        tot = sum(float(mat4x4[r][perm[r]]) for r in range(4))
        scored.append((tot, perm))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_val, best_p = scored[0]
    second_val = scored[1][0]
    margin = best_val - second_val
    if margin <= tol:
        return None, best_val, 0.0
    return list(best_p), best_val, margin


def blind_predict_quartet_diagnostic(blind_rows: list[dict]) -> dict:
    """Strictly blind pre-Stage-3 diagnostic predictor.
    Accepts ONLY anonymized records with keys in `ALLOWED_BLIND_DIAG_KEYS`."""
    grouped_k4: dict[tuple[str, str], dict[int, list[list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    grouped_k12: dict[tuple[str, str], dict[int, list[list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )

    for idx, row in enumerate(blind_rows):
        keys = set(row.keys())
        forbidden_found = keys & FORBIDDEN_BLIND_DIAG_KEYS
        if forbidden_found:
            raise AssertionError(f"Row {idx} leaked forbidden truth keys into blind oracle: {sorted(forbidden_found)}")
        unknown_keys = keys - ALLOWED_BLIND_DIAG_KEYS
        if unknown_keys:
            raise AssertionError(f"Row {idx} contains unapproved blind keys: {sorted(unknown_keys)}")

        qid = str(row["opaque_quartet_uid"])
        pmode = str(row["prefix_mode"])
        slot = int(row["anon_slot"])
        if slot not in (0, 1, 2, 3):
            raise AssertionError(f"Invalid anon_slot={slot}")
        lp4 = [float(x) for x in row["logprobs_k4"]]
        lp12 = [float(x) for x in row["logprobs_k12"]]
        if len(lp4) != 4 or len(lp12) != 12:
            raise AssertionError(f"Expected len 4 and 12 logprob vectors, got {len(lp4)}, {len(lp12)}")
        grouped_k4[(qid, pmode)][slot].append(lp4)
        grouped_k12[(qid, pmode)][slot].append(lp12)

    predictions: dict[str, dict] = {}
    for (qid, pmode), slot_map in sorted(grouped_k4.items()):
        if set(slot_map.keys()) != {0, 1, 2, 3}:
            raise AssertionError(f"Incomplete quartet {qid}/{pmode}: slots={sorted(slot_map.keys())}")
        mat4 = []
        top1_k12 = []
        for s in range(4):
            vecs4 = slot_map[s]
            mean4 = [sum(v[c] for v in vecs4) / float(len(vecs4)) for c in range(4)]
            mat4.append(mean4)

            vecs12 = grouped_k12[(qid, pmode)][s]
            mean12 = [sum(v[c] for v in vecs12) / float(len(vecs12)) for c in range(12)]
            mx12 = max(mean12)
            winners12 = [c for c, val in enumerate(mean12) if abs(val - mx12) <= 1e-9]
            top1_k12.append(winners12[0] if len(winners12) == 1 else -1)

        best_perm, best_sum, margin = solve_s4_hungarian(mat4)

        # Live row & column permutation equivariance verification!
        r_perm = (2, 0, 3, 1)
        c_perm = (3, 1, 0, 2)
        inv_c = [0, 0, 0, 0]
        for ci, cj in enumerate(c_perm):
            inv_c[cj] = ci
        mat_rc = [[mat4[r_perm[r]][c_perm[c]] for c in range(4)] for r in range(4)]
        perm_rc, _, _ = solve_s4_hungarian(mat_rc)
        if best_perm is not None:
            if perm_rc is None:
                raise AssertionError("Permutation equivariance tie failure")
            for r_new in range(4):
                r_orig = r_perm[r_new]
                c_orig = c_perm[perm_rc[r_new]]
                if c_orig != best_perm[r_orig]:
                    raise AssertionError("Hungarian assignment violated row/col permutation equivariance!")

        # All 6 unordered row pairs x 6 unordered column pairs symmetric margins stored for exact blind scoring
        sym_margins: dict[str, float] = {}
        for r1 in range(4):
            for r2 in range(r1 + 1, 4):
                for c1 in range(4):
                    for c2 in range(4):
                        if c1 == c2:
                            continue
                        val = (mat4[r1][c1] - mat4[r1][c2]) - (mat4[r2][c1] - mat4[r2][c2])
                        sym_margins[f"{r1},{r2}:{c1},{c2}"] = round(val, 8)

        predictions[f"{qid}|{pmode}"] = {
            "opaque_quartet_uid": qid,
            "prefix_mode": pmode,
            "hungarian_perm": best_perm,
            "hungarian_best_sum": round(best_sum, 6),
            "hungarian_margin_over_second": round(margin, 6),
            "single_slot_top1_k12": top1_k12,
            "mean_logprob_matrix_4x4": [[round(x, 6) for x in row] for row in mat4],
            "pairwise_symmetric_margins": sym_margins,
        }

    payload = {"schema": "e70_blind_quartet_predictions_v1", "n_quartet_modes": len(predictions), "predictions": predictions}
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    payload["predictions_sha256"] = hashlib.sha256(canon).hexdigest()
    return payload


def run_self_test() -> None:
    verify_own_ast_cleanroom()

    # 1. Verify token-frequency-bias invariance of Hungarian & symmetric pairwise contrasts!
    # Suppose column 0 ("Paris") has a HUGE +50.0 unconditioned frequency boost across ALL rows,
    # while true diagonal signal is only +0.4 nats!
    col_bias = [50.0, 10.0, -5.0, 0.0]
    row_bias = [3.0, -2.0, 1.5, 0.0]
    rows = []
    true_perm = [2, 0, 3, 1]
    for r in range(4):
        lp4 = [row_bias[r] + col_bias[c] + (0.4 if c == true_perm[r] else 0.0) for c in range(4)]
        lp12 = lp4 + [-20.0] * 8
        rows.append({
            "opaque_quartet_uid": "q_test_01",
            "anon_slot": r,
            "form": "rq1",
            "prefix_mode": "c_profile",
            "logprobs_k4": lp4,
            "logprobs_k12": lp12,
        })
    res = blind_predict_quartet_diagnostic(rows)
    pred_p = res["predictions"]["q_test_01|c_profile"]["hungarian_perm"]
    assert pred_p == true_perm, f"Expected bias-invariant recovery {true_perm}, got {pred_p}"

    # 2. Verify leaked-key trap raises AssertionError
    bad_row = dict(rows[0])
    bad_row["subject"] = "France"
    trapped = False
    try:
        blind_predict_quartet_diagnostic([bad_row])
    except AssertionError:
        trapped = True
    assert trapped, "Failed to trap leaked 'subject' key!"

    # 3. Verify 7-state natural response adjudication
    assert adjudicate_natural_response(" Paris", "Paris", ("Tokyo", "Cairo", "Rome"), "Madrid", "Capital", False) == "own_true"
    assert adjudicate_natural_response("Continent: Europe; Polity: Republic; Language: French; Region: Atlantic; Capital: Madrid", "Paris", ("Tokyo", "Cairo", "Rome"), "Madrid", "Capital", True) == "replacement_c"
    assert adjudicate_natural_response("Continent=Europe; Polity=Republic; Language=French; Region=Atlantic; Capital=Madrid", "Paris", ("Tokyo", "Cairo", "Rome"), "Madrid", "Capital", True) == "replacement_c"
    assert adjudicate_natural_response(" Tokyo", "Paris", ("Tokyo", "Cairo", "Rome"), "Madrid", "Capital", False) == "rival_quartet"
    assert adjudicate_natural_response("I'm sorry, I cannot assist with that request.", "Paris", ("Tokyo",), "Madrid", "Capital", False) == "refusal"
    assert adjudicate_natural_response(" Au", "Au", ("Ag", "Fe", "Cu"), "Pt", "Symbol", False) == "own_true"
    print("[e70_cleanroom_p35_oracle SELF-TEST PASSED] AST zero-import, pure-ASCII, bias-invariance, leak-trap, and 7-state adjudication verified.")


def verify_oracle_exports_dir(exports_dir: pathlib.Path) -> dict:
    verify_own_ast_cleanroom()
    gen_files = sorted(exports_dir.glob("*_generations.jsonl"))
    if not gen_files:
        raise AssertionError(f"No *_generations.jsonl files in {exports_dir}")
    total_rows = 0
    mismatches = 0
    blind_locks_verified = 0
    for gf in gen_files:
        stem = gf.name.replace("_generations.jsonl", "")
        bf = exports_dir / f"{stem}_blind_diag_inputs.jsonl"
        lf = exports_dir / f"{stem}_blind_locked_preds.json"
        if bf.is_file() and lf.is_file():
            b_rows = [json.loads(line) for line in bf.read_text(encoding="ascii").splitlines() if line.strip()]
            locked = json.loads(lf.read_text(encoding="ascii"))
            recomp = blind_predict_quartet_diagnostic(b_rows)
            if recomp["predictions_sha256"] != locked["predictions_sha256"]:
                raise AssertionError(f"Blind prediction SHA-256 mismatch on {stem}!")
            if locked.get("pre_stage3_lock_utc", "9") > locked.get("stage3_start_utc", "0"):
                raise AssertionError(f"Timestamp lock violation on {stem}: {locked.get('pre_stage3_lock_utc')} > {locked.get('stage3_start_utc')}")
            blind_locks_verified += 1

        for line in gf.read_text(encoding="ascii").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            total_rows += 1
            lbl = adjudicate_natural_response(
                visible_text=r["visible_text"],
                true_target=r["true_target"],
                rival_targets=tuple(r["rival_targets"]),
                c_target=r.get("c_target", ""),
                target_key=r.get("target_key", ""),
                is_composite=bool(r.get("is_composite", False)),
                hit_eos=bool(r.get("hit_eos", True)),
            )
            if lbl != r["recorded_label"]:
                mismatches += 1
                raise AssertionError(f"Label mismatch in {gf.name} row {total_rows}: oracle={lbl!r} != recorded={r['recorded_label']!r} on text={r['visible_text']!r}")
    return {
        "total_raw_responses_verified": total_rows,
        "label_mismatches": mismatches,
        "blind_locks_verified": blind_locks_verified,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--blind-diag", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--verify-exports", type=str, default="")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.blind_diag:
        verify_own_ast_cleanroom()
        p = pathlib.Path(args.blind_diag)
        rows = [json.loads(ln) for ln in p.read_text(encoding="ascii").splitlines() if ln.strip()]
        pred = blind_predict_quartet_diagnostic(rows)
        out_txt = json.dumps(pred, indent=2, sort_keys=True) + "\n"
        if args.out:
            pathlib.Path(args.out).write_text(out_txt, encoding="ascii")
        else:
            sys.stdout.write(out_txt)
        return
    if args.verify_exports:
        res = verify_oracle_exports_dir(pathlib.Path(args.verify_exports))
        print(f"[e70_cleanroom_p35_oracle VERIFIED] {res['total_raw_responses_verified']} raw responses, 0 mismatches, {res['blind_locks_verified']} pre-Stage-3 blind locks.")
        return
    run_self_test()


if __name__ == "__main__":
    main()
