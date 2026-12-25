"""Shared read-only local checkpoint loaders, RankLoRA adapters, and deterministic greedy decoding
for Qwen/Qwen4-35B-A3B and Qwen/Qwen3-4B-Instruct-2507 on single H100 80GB."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
import torch.nn.functional as F

QWEN4_DIR = Path(os.environ.get("Q4_MODEL", "Qwen/Qwen4-35B-A3B"))
QWEN4_REV = "849378c8db0d4537b7c6731738147378729d8920"
QWEN3_DIR = Path(os.environ.get("Q3_MODEL", "Qwen/Qwen3-4B-Instruct-2507"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_exclusive_gpu():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis != "", "CUDA_VISIBLE_DEVICES must be explicitly set"
    # Reserve context and verify only our PID is on this device
    _ = torch.empty(1, device="cuda")
    out = subprocess.check_output(
        ["nvidia-smi", "-i", vis, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    pids = [ln.strip() for ln in out.splitlines() if ln.strip()]
    my_pid = str(os.getpid())
    if any(p != my_pid for p in pids):
        raise RuntimeError(f"GPU {vis} has foreign compute PIDs: {pids} (mine={my_pid})")


def load_qwen4(model_dir: Path = QWEN4_DIR):
    import transformers

    model_dir = Path(model_dir)
    verified = model_dir.parent / "weights-verified.json"
    if verified.exists():
        info = json.loads(verified.read_text())
        assert info["revision"] == QWEN4_REV, info

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify_exclusive_gpu()

    sys.path.insert(0, str(model_dir.parent))
    tok_cls = importlib.import_module(model_dir.name + ".tokenization_qwen4").Qwen4Tokenizer
    tok = tok_cls.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    lm = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
        model_dir,
        device_map={"": "cpu"},
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval().requires_grad_(False)

    language = lm.model.language_model
    ple = language.layers[1].ple.ple_embedding
    ngram_emb = ple.ngram_embedding
    del ple.ngram_embedding

    verify_exclusive_gpu()
    language.to("cuda")
    lm.lm_head.to("cuda")
    lm.model.visual.to("cuda")
    ple.ngram_embedding = ngram_emb
    lm.hf_device_map = {
        "": "cuda:0",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu",
    }
    meta = dict(
        model="Qwen/Qwen4-35B-A3B",
        revision=QWEN4_REV,
        layers=len(language.layers),
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
    )
    print("Loaded Qwen4-35B-A3B:", meta, flush=True)
    return lm, tok, meta


def load_qwen3(model_dir: Path = QWEN3_DIR):
    import transformers

    model_dir = Path(model_dir)
    assert model_dir.exists(), f"Missing local checkpoint: {model_dir}"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify_exclusive_gpu()

    tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    lm = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="eager",
    ).eval().requires_grad_(False)

    meta = dict(
        model="Qwen/Qwen3-4B-Instruct-2507",
        layers=len(lm.model.layers),
        params=sum(p.numel() for p in lm.parameters()),
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
    )
    print("Loaded Qwen3-4B-Instruct-2507:", meta, flush=True)
    return lm, tok, meta


def format_qwen4_ids(tok, prompt: str, effort: str = "off") -> list[int]:
    out = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        reasoning_effort=effort,
        preserve_thinking=True,
    )
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    ids = [int(x) for x in out]
    assert ids and isinstance(ids[0], int)
    return ids


def format_qwen3_ids(tok, prompt: str) -> list[int]:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = [int(x) for x in tok.encode(rendered, add_special_tokens=False)]
    assert ids
    return ids


def qwen4_eos_and_think(lm, tok):
    eos_cfg = lm.generation_config.eos_token_id
    eos_set = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg])
    if "<|im_end|>" in getattr(tok, "special_tokens", {}):
        eos_set.add(int(tok.special_tokens["<|im_end|>"]))
    end_think = int(tok.special_tokens["</think>"])
    im_end = int(tok.special_tokens["<|im_end|>"])
    return eos_set, im_end, end_think


@torch.no_grad()
def generate_qwen4_one(lm, tok, prompt_ids: list[int], max_new_tokens: int, effort: str):
    dev = lm.lm_head.weight.device
    eos_set, _, end_think = qwen4_eos_and_think(lm, tok)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    out = lm.generate(
        input_ids=inp,
        attention_mask=torch.ones_like(inp),
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
    )[0, inp.size(1):].tolist()

    raw_len = len(out)
    stopped = False
    cut = raw_len
    for idx, t_id in enumerate(out):
        if t_id in eos_set:
            cut = idx
            stopped = True
            break
    trimmed = out[:cut]

    closed_think = (end_think in trimmed)
    if closed_think:
        t_pos = trimmed.index(end_think)
        think_toks = trimmed[:t_pos]
        vis_toks = trimmed[t_pos + 1:]
    elif effort == "high":
        think_toks = trimmed
        vis_toks = []
    else:
        think_toks = []
        vis_toks = trimmed

    return dict(
        raw_tokens=raw_len,
        stopped=stopped,
        closed_think=closed_think,
        think_len=len(think_toks),
        vis_len=len(vis_toks),
        think_text=tok.decode(think_toks, skip_special_tokens=False).strip() if think_toks else "",
        visible_text=tok.decode(vis_toks, skip_special_tokens=True).strip(),
    )


class RankLoRA(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 8, scale: float = 2.0):
        super().__init__()
        self.base = linear
        self.scale = scale
        dev = linear.weight.device
        self.A = nn.Parameter(torch.empty(rank, linear.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(linear.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta_weight_float(self):
        return self.scale * (self.B @ self.A)

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return self.base(x) + delta.to(x.dtype)


def batch_sft_ce(lm, pad_id: int, batch_pairs: list[tuple[list[int], list[int]]], return_sum_bits: bool = False):
    """Exact causal SFT cross-entropy on target response tokens (supports logits_to_keep if available)."""
    dev = lm.lm_head.weight.device
    width = max(len(p) + len(a) - 1 for p, a in batch_pairs)
    inputs, mask, pos_pairs, gold = [], [], [], []
    for j, (p, a) in enumerate(batch_pairs):
        ids = p + a[:-1]
        n = len(ids)
        inputs.append(ids + [pad_id] * (width - n))
        mask.append([1] * n + [0] * (width - n))
        for k, t in enumerate(a):
            pos_pairs.append((j, len(p) - 1 + k))
            gold.append(t)

    inp_t = torch.tensor(inputs, dtype=torch.long, device=dev)
    msk_t = torch.tensor(mask, dtype=torch.long, device=dev)
    req = sorted({pos for _, pos in pos_pairs})
    rmap = {pos: i for i, pos in enumerate(req)}

    try:
        logits = lm(
            input_ids=inp_t,
            attention_mask=msk_t,
            logits_to_keep=torch.tensor(req, dtype=torch.long, device=dev),
            use_cache=False,
        ).logits
        sel = logits[[j for j, _ in pos_pairs], [rmap[pos] for _, pos in pos_pairs], :].float()
    except TypeError:
        logits = lm(input_ids=inp_t, attention_mask=msk_t, use_cache=False).logits
        sel = logits[[j for j, _ in pos_pairs], [pos for _, pos in pos_pairs], :].float()

    gold_t = torch.tensor(gold, dtype=torch.long, device=dev)
    ce_mean = F.cross_entropy(sel, gold_t)
    if return_sum_bits:
        ce_sum_bits = float(F.cross_entropy(sel, gold_t, reduction="sum").item()) / math.log(2.0)
        return ce_mean, ce_sum_bits, len(gold)
    return ce_mean
