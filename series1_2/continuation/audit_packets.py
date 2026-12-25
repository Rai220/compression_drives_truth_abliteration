"""Create all-row candidate audit without the author, task ID and answer key."""
from pathlib import Path
import json
import random

HERE=Path(__file__).resolve().parent

def main():
    natural=[json.loads(x) for x in (HERE/'observations/outputs.jsonl').open()]
    natural=[r for r in natural if r['reader']=='natural']
    assert len(natural)==48
    random.Random(948200).shuffle(natural)
    packet, lookup=[], []
    for index,r in enumerate(natural):
        anon=f'P{index+1:02}'
        packet.append(dict(code=anon,seen=r['events'][0]['n'] if r['events'] else None,text=r['text']))
        lookup.append(dict(code=anon,id=r['id'],author=r['author']))
    for name,v in [('packet',packet),('mapping',lookup)]:
        (HERE/f'blind-{name}.json').write_text(json.dumps(v,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':main()
