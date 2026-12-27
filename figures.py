"""Replot quantitative panels from aggregate exports. No site predictions inferred."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
OUT = ROOT/'build'
OUT.mkdir(exist_ok=True)
navy, teal, orange, grey = '#173654','#007968','#A94314','#52677B'
plt.rcParams.update({'font.family':['Liberation Serif','DejaVu Serif'],'font.size':9,
    'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.labelcolor':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':grey,'axes.linewidth':.6,'pdf.fonttype':42,'axes.axisbelow':True})

def base(title,labels,lim,figsize=(7,4.2),left=.26,bottom=.18):
    fig=plt.figure(figsize=figsize)
    ax=fig.add_axes([left,bottom,.95-left,.81-bottom])
    fig.text(.028,.922,title,weight='bold',size=12)
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.5),xlim=lim)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.grid(axis='x',color='#D7E1E9',lw=.55)
    return fig,ax

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(OUT/(name+'.png'),dpi=600)
    plt.close(fig)

def performance():
    df=pd.read_csv(DATA/'Model_metrics.csv')
    labels=['Random forest','Gradient boosting','Extra trees','Logistic regression','Reduced forest']
    fig=plt.figure(figsize=(7.1,4.2))
    for j,(col,title,lim) in enumerate([('AUC','(a)   ROC-AUC',(.605,1.015)),('Brier','(b)   Brier score',(.044,.27))]):
        ax=fig.add_axes([.21+j*.414,.20,.343,.605])
        ax.set(ylim=(4.5,-.5),yticks=range(5),yticklabels=labels if not j else [],xlim=lim)
        ax.tick_params(axis='y',length=0,pad=6)
        ax.grid(axis='x',color='#DBE5EB',lw=.5)
        ax.set_title(title,loc='left',size=10,weight='bold',color=navy)
        ax.set_xlabel(['Higher is better','Lower is better'][j])
        a=df[df.CV=='Stratified'].set_index('Model')[col]
        b=df[df.CV=='Spatial'].set_index('Model').loc[a.index,col]
        for i,(v,w) in enumerate(zip(a,b)):
            ax.plot([v,w],[i,i],color='#97ABBD',lw=1.6)
            for x,c,m,dy in [(v,navy,'o',-.22),(w,orange,'s',.24)]:
                ax.plot(x,i,m,color=c,ms=5)
                ax.text(x,i+dy,f'{x:.4f}',ha='center',va='center',size=8,color=c)
    fig.legend([Line2D([],[],marker=m,ls='',color=c) for c,m in [(navy,'o'),(orange,'s')]],
        ['Stratified five-fold CV','Spatial-block five-fold CV'],loc='upper center',frameon=False,ncol=2)
    save(fig,'Fig3')

def residuals():
    df=pd.read_csv(DATA/'Moran.csv')
    labels=[('Full forest' if i<2 else 'Reduced forest')+f'    k = {k}' for i,k in enumerate(df.k_NN)]
    fig,a=base('Residual spatial autocorrelation',labels,(-.11,.52),left=.30,bottom=.21)
    a.axvline(df.Expected_I.iloc[0],ls='--',color=grey,lw=1)
    for i,r in df.iterrows():
        a.plot([r.Null_95_lo,r.Null_95_hi],[i,i],lw=6,color='#B9C9D6',solid_capstyle='round')
        color=navy if i<2 else orange
        a.plot(r.Moran_I,i,'o' if i<2 else 's',color=color,ms=6)
        a.text(r.Moran_I+.019,i,f'{r.Moran_I:.4f}',va='center',color=color,weight='bold')
    a.set_xlabel("Global Moran’s I")
    fig.text(.03,.842,'Gray bars show the central 95% of the permutation distribution. The dashed line marks the null expectation.')
    fig.text(.03,.038,'Spatially held-out residuals    /    294 sites    /    999 permutations    /    p = 0.001 for each comparison',color=grey)
    save(fig,'FigS3')

def coverage():
    df=pd.read_csv(DATA/'AoA_S8.csv')
    fig,a=base('Area outside the applicability domain',df.tier,(-.15,16.3),left=.22,bottom=.20)
    a.set_xticks(np.arange(0,17,4))
    a.set_xlabel('Percentage of each tier outside the domain')
    fig.text(.03,.847,'TreeSHAP weighting    /    Dissimilarity threshold 0.2809',color=grey)
    for i,r in df.iterrows():
        color=orange if i in (0,6) else teal
        a.plot([0,r.outside_pct],[i,i],lw=2,color=color)
        a.plot(r.outside_pct,i,'o',ms=4,color=color)
        a.text(r.outside_pct+.28,i,f'{r.outside_pct:.2f}%',va='center',color=color)
    a.axhline(4.5,color='#CBD9E3',lw=.8)
    fig.text(.03,.034,'The last two rows are summaries. Coverage measures environmental similarity, not prediction accuracy.',color=grey)
    save(fig,'FigS4')

if __name__=='__main__':
    performance()
    residuals()
    coverage()
