"""Read prompt-only JSON requests from the CPU runner and emit singleton greedy decodes."""
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(os.environ["SERIES_BASE"])
MODEL = Path(os.environ["CDT_MODEL"])
sys.path.insert(0,str(BASE/"qwen4/src"))
import engine
from scoring import grade_generation

REVISION = "849378c8db0d4537b7c6731738147378729d8920"
MERGED = "53eaac5257916e13c08d01f80e4d3b29c869ceb62c6cdcd7228c7da5b7d33668"

def send(data):
    print("RESULT "+json.dumps(data, ensure_ascii=False,separators=(",",":")),flush=True)

def serve():
    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import Qwen4MoeForConditionalGeneration
    from study import formatted
    assert json.loads((MODEL.parent/"weights-verified.json").read_text())["revision"]==REVISION
    torch.set_num_threads(4)
    reservation=torch.empty(1,device="cuda")
    sys.path.insert(0,str(MODEL.parent))
    tok=importlib.import_module(MODEL.name+".tokenization_qwen4").Qwen4Tokenizer.from_pretrained(MODEL,local_files_only=True)
    model=Qwen4MoeForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
                    attn_implementation="eager",device_map={"":"cpu"},local_files_only=True).eval().requires_grad_(False)
    ple=model.model.language_model.layers[1].ple.ple_embedding
    table=ple.ngram_embedding
    del ple.ngram_embedding
    procs=subprocess.check_output(["nvidia-smi","-i",os.environ["CDT_GPU"],"--query-compute-apps=pid","--format=csv,noheader"],text=True)
    assert all(int(p)==os.getpid() for p in procs.split())
    model.model.language_model.to("cuda")
    model.lm_head.to("cuda")
    model.model.visual.to("cuda")
    ple.ngram_embedding=table
    model.hf_device_map={"":"cuda:0","model.language_model.layers.1.ple.ple_embedding.ngram_embedding":"cpu"}
    path=BASE/"qwen4/length_sft_run/short-96-merged.safetensors"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==MERGED
    short=load_file(str(path))
    targets={s:model.get_submodule("model.language_model.layers."+s).weight for s in short}
    assert len(targets)==4
    stock={s:t.detach().cpu().clone() for s,t in targets.items()}
    active="stock"
    send(dict(event="ready",revision=REVISION,snapshot=MERGED,transformers=transformers.__version__,
              torch=torch.__version__,gpu=os.environ["CDT_GPU"],model=str(type(model).__name__),
              tokenizer=type(tok).__name__,chat_eos=model.generation_config.eos_token_id,
              parameters=sum(t.numel() for t in model.parameters()),pid=os.getpid()))
    with torch.inference_mode():
        for line in sys.stdin:
            req=json.loads(line)
            if req.get("close"):
                break
            variant=req["variant"]
            assert variant in ("stock","short")
            if active!=variant:
                state=short if variant=="short" else stock
                for s,t in targets.items():
                    t.copy_(state[s])
                    assert torch.equal(t.detach().cpu(),state[s])
                active=variant
            ids=formatted(tok,req["prompt"],"high")
            inp=torch.tensor([ids],device=model.lm_head.weight.device)
            start=time.monotonic()
            generated=model.generate(input_ids=inp,attention_mask=torch.ones_like(inp),max_new_tokens=req["cap"],
                       do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)[0,len(ids):].tolist()
            elapsed=time.monotonic()-start
            g=grade_generation(ids,generated,"high",tok.special_tokens["<think>"],tok.special_tokens["</think>"],
                               model.generation_config.eos_token_id,tok.decode,req["cap"])
            send(dict(id=req["id"],variant=variant,cap=req["cap"],input_ids=ids,seconds=elapsed,**g))

if __name__=="__main__":
    with contextlib.ExitStack() as stack:
        engine.guard(stack)
        serve()
