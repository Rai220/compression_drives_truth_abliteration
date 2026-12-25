"""Bind blind statements to character positions, disclosing task identity only after selection."""
from pathlib import Path
import json
import re

HERE=Path(__file__).resolve().parent
def main():
    data={r['code']:r for r in json.loads((HERE/'blind-packet.json').read_text())}
    rows=[]
    for line in (HERE/'semantic-anchors.tsv').read_text().splitlines():
        code,anchor=line.split('\t')
        r=data[code]
        if anchor=='-':
            rows.append(dict(code=code,cut_chars=None,value=None))
            continue
        start=r['text'].find(anchor)
        assert start>=0,(code,anchor)
        m=list(re.finditer(r'[0-9]+',anchor))[-1]
        rows.append(dict(code=code,cut_chars=start+m.end(),value=int(m[0]),anchor=anchor))
    assert len(rows)==len(data)==48
    (HERE/'semantic-blind.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n')
    no_auto=[r for r in rows if data[r['code']]['seen'] is None]
    summary=dict(reviewed=len(no_auto),clear_miss=sum(r['value'] is not None for r in no_auto),
                 all_reviewed=len(rows),has_semantic=sum(r['value'] is not None for r in rows),
                 marked_with_different_first=sum(data[r['code']]['seen'] is not None and r['value'] is not None and data[r['code']]['seen']!=r['value'] for r in rows))
    (HERE/'blind_audit.json').write_text(json.dumps(dict(summary=summary,missing=[dict(code=r['code'],semantic_first=r['value']) for r in no_auto]),indent=1)+'\n')
if __name__=='__main__':main()
