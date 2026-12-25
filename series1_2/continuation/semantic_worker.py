"""Repeat the paired singleton generation at the frozen, blind semantic cut."""
import contextlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from worker import HERE, OUT, OLD, MODEL, SHORT_SHA, REV, CAP, engine, hashfile
from event import events


def run():
    import torch
    from transformers import Qwen4MoeForConditionalGeneration, LogitsProcessorList
    from safetensors.torch import load_file
    from run_transfer import put
    from sft_study import SITES,where
    from run_mgsm import append,dump,sha
    before=time.time()
    src=json.loads((OUT/'engine.json').read_text())
    for name,h in src['source_config']['inference_config_sha256'].items():assert hashfile(MODEL/name)==h
    assert json.loads((MODEL.parent/'weights-verified.json').read_text())['revision']==src['revision']==REV
    torch.set_num_threads(4)
    reservation=torch.empty(1,device='cuda')
    sys.path.insert(0,str(MODEL.parent))
    tok=importlib.import_module(MODEL.name+'.tokenization_qwen4').Qwen4Tokenizer.from_pretrained(MODEL,local_files_only=True)
    model=Qwen4MoeForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cpu'},
        local_files_only=True).eval().requires_grad_(False)
    pids=subprocess.check_output(['nvidia-smi','-i',str(engine.INDEX),'--query-compute-apps=pid','--format=csv,noheader'],text=True)
    assert all(int(pid)==os.getpid() for pid in pids.strip().splitlines())
    language=model.model.language_model
    ple=language.layers[1].ple.ple_embedding
    emb=ple.ngram_embedding
    del ple.ngram_embedding
    language.to('cuda');model.lm_head.to('cuda');model.model.visual.to('cuda')
    ple.ngram_embedding=emb
    model.hf_device_map={'':'cuda:0','model.language_model.layers.1.ple.ple_embedding.ngram_embedding':'cpu'}
    snap=OLD/'length_sft_run/short-96-merged.safetensors'
    assert hashfile(snap)==src['snapshot']==SHORT_SHA
    short=load_file(str(snap))
    base={s:getattr(p,k).weight.detach().cpu().clone() for s in SITES for p,k in [where(model,s)]}
    eos=set(model.generation_config.eos_token_id)
    originals={(r['id'],r['author'],r['reader']):r for r in [json.loads(l) for l in (OUT/'outputs.jsonl').open()]}
    assert len(originals)==240
    inp={int(k):v for k,v in json.loads((OUT/'inputs.json').read_text()).items()}
    labels=json.loads((HERE/'semantic-blind.json').read_text())
    mapping={r['code']:r for r in json.loads((HERE/'blind-mapping.json').read_text())}
    blind={r['code']:r for r in json.loads((HERE/'blind-packet.json').read_text())}
    plans=[]
    for row in labels:
        anon=row['code']
        i,author=mapping[anon]['id'],mapping[anon]['author']
        orig=originals[i,author,'natural']
        assert orig['text']==blind[anon]['text']==tok.decode(orig['raw_ids'])
        target=row['cut_chars']
        cut=None
        if target is not None:
            text=orig['text'][:target]
            assert text.endswith(str(row['value']))
            ids=orig['raw_ids']
            low,high=1,len(ids)
            while low < high:
                mid=(low+high)//2
                if tok.decode(ids[:mid]).startswith(text):high=mid
                else:low=mid+1
            cut=low
            assert tok.decode(ids[:cut]).startswith(text) and not tok.decode(ids[:cut-1]).startswith(text)
        plans.append(dict(code=anon,id=i,author=author,cut=cut,value=row['value'],channel=(
             'visible' if cut and tok.special_tokens['</think>'] in orig['raw_ids'][:cut] else 'thought') if cut else None))
    assert len(plans)==48
    dump(OUT/'semantic-cuts.json',plans)
    dump(OUT/'semantic-engine.json',dict(start=before,pid=os.getpid(),revision=REV,snapshot=SHORT_SHA,card=engine.INDEX,
            loading_seconds=time.time()-before,cap=CAP,annotation_hash=hashfile(HERE/'semantic-labels.sha256')))
    raw=OUT/'semantic-outputs.jsonl'
    cache={}
    if raw.exists():
        for l in raw.open():
            r=json.loads(l);key=r['id'],r['author'],r['reader'];assert key not in cache;cache[key]=r

    @torch.inference_mode()
    def replay(prompt,prefix):
        class Force:
            def __call__(self,input_ids,scores):
                pos=input_ids.shape[-1]-len(prompt)
                if pos<len(prefix):
                    scores.fill_(float('-inf'));scores[:,prefix[pos]]=0
                return scores
        t=torch.tensor([prompt],device=model.lm_head.weight.device)
        return model.generate(input_ids=t,attention_mask=torch.ones_like(t),max_new_tokens=CAP,do_sample=False,
                          use_cache=True,pad_token_id=tok.pad_token_id,logits_processor=LogitsProcessorList([Force()]))[0,len(prompt):].tolist()
    try:
        for reader in ('stock','short'):
            if reader=='short':put(model,short)
            for p in plans:
                i,a,c=p['id'],p['author'],p['cut']
                key=i,a,reader
                if key in cache:continue
                row=dict(**p,reader=reader,available=c is not None,raw_ids=[],events=[],source='absent')
                if c is not None:
                    parent=originals[i,a,'natural'];pfx=parent['raw_ids'][:c]
                    source=originals[key]
                    start=time.monotonic()
                    if source['available'] and source['cut']==c:
                        ids=source['raw_ids'];method='same-primary-prefix'
                    else:
                        ids=replay(inp[i],pfx);method='new-generation'
                    assert ids[:c]==pfx
                    if a==reader:assert ids==parent['raw_ids'],('semantic self-replay differs',key)
                    row.update(raw_ids=ids,events=events(ids,tok),text=tok.decode(ids),eos=bool(ids[-1] in eos),
                        source=method,prompt_sha=sha(inp[i]),prefix_sha=sha(inp[i]+pfx),seconds=time.monotonic()-start)
                append(raw,[row]);cache[key]=row
                print('semantic',len(cache),i,a,reader,flush=True)
        assert len(cache)==96
    finally:
        put(model,base)
        dump(OUT/f'semantic-restored-{os.getpid()}.json',dict(pid=os.getpid(),start=before,end=time.time(),restored=True,rows=len(cache)))
    dump(OUT/'semantic-complete.json',dict(start=before,end=time.time(),rows=len(cache),restored=True,peak=torch.cuda.max_memory_allocated()))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    with contextlib.ExitStack() as stack:
        engine.guard(stack);run()
