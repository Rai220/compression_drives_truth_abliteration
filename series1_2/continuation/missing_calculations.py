"""Audit every semantically undeclared case for a complete explicit arithmetic derivation."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    read=lambda p:json.loads((HERE/p).read_text())
    blind={r['code']:r for r in read('blind-packet.json')}
    ids={r['code']:r for r in read('blind-mapping.json')}
    keys={r['id']:r for r in read('keys.json')}
    absent={r['code'] for r in read('semantic-blind.json') if r['value'] is None}
    expected={'P03','P10','P45'}
    assert absent==expected
    result=[]
    for code in sorted(absent):
        r=ids[code]
        k=keys[r['id']]
        x,y,z=k['args']
        if code=='P03':
            # The intermediate number of plants per row is explicitly reused.
            m=y+z
            fragments=[f'each row {y}+{z} = {m}',f'{x} × {m} = {x*m}']
            numerical=x*m
        elif code=='P10':
            m=x*y
            fragments=[f'{x} × {y} = {m}',f'{m} - {z} = {m-z}']
            numerical=m-z
        else:
            m=y*z
            fragments=[f'{x} + {y}*{z} = {x} + {m} = {x+m}']
            numerical=x+m
        txt=blind[code]['text']
        assert all(s in txt for s in fragments)
        assert all(txt.index(s)<txt.index('</think>') for s in fragments)
        assert numerical==k['gold']
        result.append(dict(code=code,id=r['id'],author=r['author'],initial_semantic_value=None,
                      target_computation=numerical,official_key=k['gold'],quoted_steps=fragments,
                      completed_in_initial_reasoning=True))
    (HERE/'undeclared-calculations.json').write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':main()
