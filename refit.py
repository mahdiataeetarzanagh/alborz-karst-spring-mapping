"""Optional reconstruction of Table 2 and ROC curves with locally supplied inputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score, brier_score_loss, f1_score
from check import read, require, OUT
from figures import plt

FEATURES = ('temp_mean_c snow_days_yr savi precip_mm_yr dist_fault_m dist_karst_fm_m '
            'slope_deg dist_lineament_m is_karst_fm dist_stream_m northness curvature').split()


def main(matrix, folds):
    print('scikit-learn',sklearn.__version__)
    x=pd.read_csv(matrix,float_precision='round_trip')
    f=pd.read_csv(folds,float_precision='round_trip')
    y=x.presence.to_numpy()
    require(len(x)==len(f)==294 and np.array_equal(f.presence,y) and sum(y==1)==sum(y==0)==147,'labels')
    require(f.block_05deg.nunique()==37 and f.spatial_fold_05deg.nunique()==5 and
            f.groupby('block_05deg').spatial_fold_05deg.nunique().max()==1,'fold integrity')
    X=x[FEATURES].to_numpy(dtype=float)
    require(np.isfinite(X).all(),'missing features')
    spatial=f.spatial_fold_05deg.to_numpy()
    designs={'Stratified':StratifiedKFold(5,shuffle=True,random_state=42),
             'Spatial':[(np.flatnonzero(spatial!=k),np.flatnonzero(spatial==k)) for k in np.unique(spatial)]}
    kw=dict(n_estimators=500,max_depth=10,min_samples_leaf=3,random_state=42)
    models={'Random Forest':RandomForestClassifier(**kw),
            'Gradient Boosting':GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=.05,random_state=42),
            'Extra Trees':ExtraTreesClassifier(**kw),
            'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)),
            'RF without lithology':RandomForestClassifier(**kw)}
    curves={}
    rows=[]
    for cv,split in designs.items():
        for name,est in models.items():
            xx=np.delete(X,[5,8],axis=1) if name=='RF without lithology' else X
            pred=cross_val_predict(est,xx,y,cv=split,method='predict_proba')[:,1]
            t=pred>=.5
            rows.append([cv,name,roc_auc_score(y,pred),average_precision_score(y,pred),
                         brier_score_loss(y,pred),t[y==1].mean()-t[y==0].mean(),f1_score(y,t)])
            curves[cv,name]=roc_curve(y,pred)[:2]
            if cv=='Spatial' and name=='Random Forest':
                require(sum((pred>=.60)&(y==1))==108,'held-out sensitivity')
    OUT.mkdir(exist_ok=True)
    metrics=['AUC','Average_precision','Brier','TSS','F1']
    keys=['CV','Model']
    df=pd.DataFrame(rows,columns=keys+metrics).set_index(keys)
    df.to_csv(OUT/'refit_metrics.csv')
    delta=df-read('Model_metrics').set_index(keys)[metrics]
    delta.to_csv(OUT/'refit_differences.csv')
    require(np.isfinite(delta.values).all() and delta.abs().values.max()<1e-8,
            'Mismatch. Check environment, row order and model settings. No new ROC figure written.')
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),layout='constrained')
    for ax,cv in zip(axes,designs):
        ax.plot([0,1],[0,1],':',color='gray')
        for name,style in zip(models,['-','--','-.',':']):
            ax.plot(*curves[cv,name],style,label=f"{name}  {df.loc[(cv,name),'AUC']:.4f}")
        ax.set(title=cv+' five-fold CV',xlabel='False positive rate',ylabel='True positive rate',
               xlim=(0,1),ylim=(0,1),aspect='equal')
        ax.legend(loc='lower right',fontsize=7)
    for ext in ['pdf','png']:
        fig.savefig(OUT/('ROC_verified.'+ext),dpi=600)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('matrix',type=Path)
    args.add_argument('folds',type=Path)
    a=args.parse_args()
    main(a.matrix,a.folds)
