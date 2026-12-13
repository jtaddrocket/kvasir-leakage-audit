"""SSR-ALC condition C1 (as published): accuracy of Kvasir-v2 images with vs without a near-duplicate in pre-training (Table 10).
Run: python analysis/06_ssr_c1.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import pandas as pd, numpy as np, glob, os, sys
R = str(RES_SSR)
P = pd.concat([pd.read_csv(f).assign(fold=int(f.split('_f')[-1][:-4])) for f in sorted(glob.glob(f'{R}/preds/C1_kvasir_f*.csv'))])
classes = sorted(P.label.unique())
P['file'] = P.path.map(os.path.basename)
P['pred_label'] = P.pred.map(dict(enumerate(classes)))
P['correct'] = P.y == P.pred
C = pd.read_csv(f'{R}/audit/kvasir_contamination.csv')
M = P.merge(C[['file','label','dup_group','dup_in_hk_labeled_pretrain','dup_in_hk_unlabeled_pretrain','contaminated']], on=['file','label'], how='left')
print('rows', len(P), 'matched', M.contaminated.notna().sum())
# check class index order
print('acc', M.correct.mean().round(4))
G = pd.read_csv(f'{R}/audit/groups.csv')
hk = G[G.source.str.contains('hyper|hk', case=False)]
print(G.source.value_counts().to_dict())
lab = G[G.subset.isna() & (G.source != 'kvasir_v2')] if 'subset' in G else hk
# HK labels of each contaminated Kvasir image's group partners (labelled HK only)
hkl = G[G.source=='hk_labeled'][['dup_group','label']].rename(columns={'label':'hk_label'})
part = M[['file','label','dup_group']].merge(hkl, on='dup_group', how='left')
part = part.groupby(['file','label']).hk_label.agg(lambda s: '|'.join(sorted(set(s.dropna()))) or 'none').reset_index()
M = M.merge(part, on=['file','label'])
M['flag'] = M.contaminated.astype(bool)
print('\n== per class: n flagged, acc flagged vs other')
rows=[]
for c,d in M.groupby('label'):
    f,o = d[d.flag], d[~d.flag]
    rows.append((c,len(f),f.correct.mean() if len(f) else np.nan, len(o), o.correct.mean()))
T = pd.DataFrame(rows, columns=['class','n_flag','acc_flag','n_other','acc_other']); T['diff']=T.acc_flag-T.acc_other
print(T.round(3).to_string())
print('\n== HK labels of partners for flagged images, by Kvasir class')
print(pd.crosstab(M[M.flag].label, M[M.flag].hk_label).to_string())
print('\n== flagged esophagitis: predictions'); print(M[M.flag & (M.label=='esophagitis')].pred_label.value_counts().to_string())
print('== other esophagitis: predictions'); print(M[~M.flag & (M.label=='esophagitis')].pred_label.value_counts().to_string())
print('\n== esophagitis by partner HK label'); print(M[M.flag & (M.label=='esophagitis')].groupby('hk_label').correct.agg(['size','mean']).to_string())
print('== z-line by partner HK label'); print(M[M.flag & (M.label=='normal-z-line')].groupby('hk_label').correct.agg(['size','mean']).to_string())
# confusion overall
print('\n== confusion (rows true)'); print(pd.crosstab(M.label, M.pred_label).to_string())
# class-standardised delta with group bootstrap
def delta(d):
    s=[];w=[]
    for c,x in d.groupby('label'):
        f,o=x[x.flag],x[~x.flag]
        if len(f) and len(o): s.append(f.correct.mean()-o.correct.mean()); w.append(len(f))
    return np.average(s,weights=w)
def boot(d, B=2000, seed=0):
    rng=np.random.default_rng(seed); g=d.dup_group.values; ug=np.unique(g)
    idx={k:np.where(g==k)[0] for k in ug}; out=[]
    for _ in range(B):
        sel=np.concatenate([idx[k] for k in rng.choice(ug,len(ug))]); out.append(delta(d.iloc[sel]))
    return np.percentile(out,[2.5,97.5])
for name,d in [('all classes',M),('excl. esophagitis',M[M.label!='esophagitis']),('landmarks only',M[M.label.isin(['normal-cecum','normal-pylorus','normal-z-line'])])]:
    print(f'Delta class-standardised ({name}): {100*delta(d):.2f} pp, 95% CI', (100*boot(d)).round(2))
M.to_csv(OUT / 'ssr_c1_merged.csv', index=False)
