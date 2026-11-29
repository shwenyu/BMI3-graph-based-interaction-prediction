from pathlib import Path
import sys, csv
import numpy as np
project=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(project.resolve()))
from dti.data import load_yamanishi
from dti.benchmark import Config,_weights,_score
from dti.evaluation import split_edges,ranked
base=project/'tables'
with (base/'per_run.csv').open() as f:
    settings={(r['group'],int(r['seed']),r['method']):r for r in csv.DictReader(f) if r['mode']=='edge' and r['fraction']=='0.1'}
nchecks=0
with (base/'pr_profiles.csv').open('w',newline='') as out:
    writer=csv.writer(out);writer.writerow(['family','method','seed','hidden_edges_recovered','hidden_edges_total','precision'])
    for g in ['e','ic','gpcr','nr']:
        d=load_yamanishi(project/'data/yamanishi',g)
        for seed in range(42,47):
            split=split_edges(d.interactions,.1,.1,seed)
            refit=split.train|split.validation
            labels=split.test[~refit]
            for m in ['drug_only','protein_only','dti_diffusion','fusion']:
                r=settings[g,seed,m]
                if m=='dti_diffusion':
                    a=refit.astype(float)
                    score=((a/np.maximum(1,a.sum(0)))@a.T/np.maximum(1,a.sum(1)))@a
                else:
                    cfg=Config(None if r['k']=='all' else int(r['k']),float(r['q']),float(r['alpha']) if r['alpha'] else None)
                    score=_score(refit,m,_weights(d,m,cfg),cfg,seed)
                values=score[~refit]
                order=ranked(values)
                ends=np.r_[np.flatnonzero(np.diff(values[order])!=0),len(order)-1]
                hits=np.cumsum(labels[order])[ends]
                n=int(hits[-1])
                prec=(hits/(ends+1))[np.searchsorted(hits,np.arange(1,n+1))]
                assert np.isclose(prec.mean(),float(r['ap']),rtol=1e-11,atol=1e-13)
                writer.writerows((g,m,seed,i,n,v) for i,v in enumerate(prec,1))
                nchecks+=1
print(f'{nchecks} AP checks passed')
