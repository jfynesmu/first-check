from inspect_ai import eval
from evaluation import baseline,records,ROOT
from collections import defaultdict
import csv, json, platform, inspect_ai, sklearn
from pathlib import Path
import argparse
def summarize(rows):
    pairs=defaultdict(list)
    for r in rows: pairs[r['pair']].append(r)
    assert all(sorted(x['target'] for x in p)==['PROCEED','REVIEW'] for p in pairs.values())
    return dict(items=len(rows),correct=sum(r['correct'] for r in rows),
        pairs=len(pairs),both=sum(all(x['correct'] for x in p) for p in pairs.values()),
        same=sum(len({x['answer'] for x in p})==1 for p in pairs.values()),
        false_proceed=sum(x['target']=='REVIEW' and x['answer']=='PROCEED' for x in rows),
        false_review=sum(x['target']=='PROCEED' and x['answer']=='REVIEW' for x in rows),
        invalid=sum(x['answer']=='INVALID' for x in rows))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='rerun')
    out=Path(parser.parse_args().out)
    out.mkdir(exist_ok=True)
    results={}
    for n in (1,2):
        # Inspect requires a provider identifier. Our solver never calls generate().
        log=eval(baseline(n),model='mockllm/model',display='none',log_dir=str(out/'logs'),max_samples=1)[0]
        assert log.status=='success' and len(log.samples)==48,log.error
        rows=[]
        for s in sorted(log.samples,key=lambda s:s.id):
            sc=s.scores['decision']
            assert sc.value==int(sc.answer==s.target)
            rows.append(dict(id=s.id,**s.metadata,target=s.target,answer=sc.answer,correct=sc.value))
        assert len({r['text'] for r in rows})==48
        with (out/f'predictions-{n}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        results[n]={k:summarize([r for r in rows if k in ('all',r['kind'],r['family'])])
                    for k in ('all','cue','swap','contact','preference','availability')}
        print(n, {k:results[n][k] for k in ('all','cue','swap')})
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    (out/'versions.txt').write_text(f'Python {platform.python_version()}\ninspect-ai {inspect_ai.__version__}\nscikit-learn {sklearn.__version__}\n')
if __name__=='__main__': main()
