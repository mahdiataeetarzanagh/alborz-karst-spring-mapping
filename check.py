"""Fail on incompatible aggregate inputs. This is not a model refit."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'build'


def read(name):
    return pd.read_csv(DATA / (name + '.csv'), float_precision='round_trip')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    OUT.mkdir(exist_ok=True)
    for line in (ROOT / 'data.sha256').read_text().splitlines():
        digest, name = line.split('  ')
        require(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name)
    models = read('Model_metrics')
    require(len(models) == 10 and models.Model.nunique() == 5, 'Model count')
    a = models.pivot(index='Model', columns='CV', values='AUC')
    a['spatial_minus_stratified'] = a.Spatial - a.Stratified
    require(round(a.loc['Gradient Boosting','spatial_minus_stratified'],4)==-.0540,'GB gap')
    require(round(a.loc['RF without lithology','Spatial']-a.loc['Random Forest','Spatial'],4)==-.2182,'Ablation')
    a.to_csv(OUT/'auc_changes.csv')
    near = read('Spatial_sensitivity').query("design == 'saved_05' and scope == 'near'")
    require(len(near)==2 and (near.springs==146).all() and (near.controls==45).all(),'Near sample')
    require(np.allclose(near.set_index('model').loc[['full','no_lith'],'AUC'],[.695,.6968],atol=.00005),'Near AUC')
    areas = read('Class_areas').iloc[:5].copy()
    require(areas.Pixel_Count.sum()==7833598 and areas.Valid_Springs.sum()==146,'Classes')
    areas['share_checked']=100*areas.Geodesic_Area_km2/areas.Geodesic_Area_km2.sum()
    areas['FR_checked']=100*areas.Valid_Springs/146/areas.share_checked
    for original,check in [('Geodesic_Area_Pct','share_checked'),('FR','FR_checked')]:
        require(np.allclose(areas[check].round(2),areas[original]),original)
    require(areas.Valid_Springs.iloc[-2:].sum()==145,'Capture')
    areas.to_csv(OUT/'areas_checked.csv',index=False)
    for name,p,adj,k in [('S3','p','p_bonferroni',5),('S4','p_raw','p_bonf_16',16)]:
        df=read(name)
        require(len(df)==k and np.allclose((df[p]*k).clip(upper=1),df[adj]),name)
    key=['score_type','subset','variable']
    scores=read('S7').query("score_type != 'score_full_rf'").set_index(key)
    table=read('Table_S7_OOF').set_index(key)
    require(len(scores)==len(table)==24 and scores.index.is_unique and table.index.is_unique,'S7 dimensions')
    require(np.allclose(table.loc[scores.index,scores.columns],scores,rtol=0,atol=1e-14),'S7 coefficients')
    ci=read('S7_intervals')
    require(len(ci)==48 and not ci.duplicated(key+['adjustment']).any(),'S7 intervals')
    for _,r in ci.iterrows():
        v=scores.loc[tuple(r[key])]
        require(v.n==r.n and v[r.adjustment+'_ci_lo']==r.low and v[r.adjustment+'_ci_hi']==r.high,'S7 bounds')
    hit=(ci.low<=0)&(ci.high>=0)
    require(hit.sum()==45 and (hit==ci.includes_zero).all() and (ci.low>0).sum()==3,'S7 zero count')
    ci[~hit].to_csv(OUT/'nonzero_intervals.csv',index=False)
    df=read('Conformal_by_seed')
    require(len(df)==84 and (df.test==294).all() and (df.hits==df.springs+df.controls).all(),'Calibration')
    require((df.test==df.single+df.both+df['empty']).all(),'Set size')
    lines=[]
    for (split,rule),block in df.groupby(['split','rule']):
        require(sorted(block.seed)==list(range(1,21))+[42],'Calibration seeds')
        x=block[block.seed!=42]
        lines.append([split,rule,100*x.hits.sum()/5880,100*x.springs.sum()/2940,
                      100*x.controls.sum()/2940,x['empty'].sum(),(100*x.hits/x.test).std()])
    result=pd.DataFrame(lines,columns=['split','rule','coverage','spring_pct','background_pct','empty','sd_pp'])
    finite=result[result.rule=='finite'].set_index('split')
    require(np.array_equal(finite.loc[['random','block'],['coverage','spring_pct']].round(2),
                           [[87.52,92.41],[88.30,90.71]]),'S10')
    result.to_csv(OUT/'conformal_checked.csv',index=False)
    print('PASS: aggregate checks. S7: 45/48 intervals include zero. See build/.')


if __name__=='__main__':
    verify()
