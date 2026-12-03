from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

project=Path(__file__).resolve().parent.parent
root=project/'tables'
dest=project/'figures'/'generated'
dest.mkdir(exist_ok=True,parents=True)
methods=['random','target_degree','drug_only','protein_only','dti_diffusion','equal_fusion','fusion']
names=['Random','Target\ndegree','Drug\nonly','Protein\nonly','DTI\ndiffusion','Equal\nfusion','Tuned\nfusion']
families=[('e','Enzymes','#22677F','o','-'),('ic','Ion channels','#BC6C2D','^','--'),('gpcr','GPCRs','#8C5797','s',':'),('nr','Nuclear receptors','#446652','D','-.')]
metrics=[('ap','Average precision'),('auroc','AUROC'),('score_ms','Scoring time'),('drug_p10','Per-drug precision@10'),('drug_r10','Per-drug recall@10')]
def draw(filename,single):
    with open(root/('per_run.csv' if single else 'summary.csv')) as inp:
        data={(r['group'],r['method']):r for r in csv.DictReader(inp) if r['mode']=='edge' and r['fraction']=='0.1' and (not single or r['seed']=='42')}
    assert all((g,m) in data for g,*_ in families for m in methods)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#A9B4B9','axes.titlecolor':'#213840','xtick.color':'#4A575C','ytick.color':'#4A575C'})
    fig,axes=plt.subplots(2,3,figsize=(15,8.25))
    fig.subplots_adjust(left=.062,right=.974,top=.799,bottom=.128,wspace=.22,hspace=.58)
    fig.text(.061,.943,'Drug–target interaction benchmark',size=25,weight='bold',color='#24353B')
    fig.text(.062,.897,'Random edge holdout   /   80% train · 10% validation · 10% test   /   '+('Seed 42' if single else 'Means across five splits (seeds 42–46)'),size=12,color='#56666B')
    for ax,(metric,title) in zip(axes.flat,metrics):
        ax.set_title(title,loc='left',size=14,weight='bold',pad=12)
        for g,label,c,m,ls in families:
            y=[float(data[g,met][metric+('' if single else '_mean')]) for met in methods]
            ax.plot(range(7),y,label=label,color=c,ls=ls,marker=m,ms=4.5,lw=1.8,markeredgewidth=.5,markeredgecolor='white')
        ax.set_xticks(range(7),names,fontsize=8.3); ax.set_xlim(-.22,6.22)
        ax.grid(axis='y',color='#DBE2E4',lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
        if metric=='score_ms':
            ax.set_yscale('log');ax.set_yticks([.003,.01,.03,.1,.3,1,3],['0.003','0.01','0.03','0.1','0.3','1','3'])
            ax.tick_params(axis='y',which='minor',length=0)
            ax.set_ylabel('Milliseconds (log scale)',fontsize=9)
        else:
            maxy={'ap':.8,'auroc':1,'drug_p10':.25,'drug_r10':1}[metric]
            ax.set_ylim(-maxy*.025,maxy+.005); ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    leg=axes[1,2];leg.axis('off')
    leg.text(.04,.95,'Target families',transform=leg.transAxes,va='top',color='#24353B',size=14,weight='bold')
    handles,labs=axes[0,0].get_legend_handles_labels()
    leg.legend(handles,labs,loc='upper left',bbox_to_anchor=(.025,.86),frameon=False,handlelength=3,labelspacing=.7,fontsize=11)
    fig.text(.062,.037,'Top-10 metrics are averaged over drugs with hidden test edges. Timing covers scoring only.   ·   Yamanishi et al. (2008)   ·   Figure assisted by OpenAI Codex',color='#51636B',size=9)
    for ext in ['png','pdf']:fig.savefig(dest/(filename+'.'+ext),dpi=220,facecolor='white')
    plt.close(fig)
draw('five_split_mean',False)
draw('seed_42',True)
