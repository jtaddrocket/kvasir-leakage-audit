"""SSR-ALC C1 vs C2 (overlap removed from pre-training): McNemar, class-standardised gap and its change (Table 10, Sect. SSR-ALC).
Run after 06: python analysis/07_ssr_c2.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import pandas as pd, numpy as np, glob, os, sys
from scipy import stats
R=str(RES_SSR)
def load(prefix):
    P=pd.concat([pd.read_csv(f).assign(fold=int(f.split('_f')[-1][:-4])) for f in sorted(glob.glob(f'{R}/preds/{prefix}_f*.csv'))])
    P['file']=P.path.map(os.path.basename); P['correct']=(P.y==P.pred)
    cl=sorted(P.label.unique()); P['pred_label']=P.pred.map(dict(enumerate(cl)))
    return P[['file','label','fold','correct','pred_label']]
A=load('C1_kvasir'); B=load('C2_kvasir')
print('C1',len(A),'C2',len(B), 'dups C2', B.duplicated(['file','label']).sum())
M1=pd.read_csv(OUT / 'ssr_c1_merged.csv')[['file','label','flag','hk_label','dup_group']]
D=A.merge(B,on=['file','label'],suffixes=('_1','_2')).merge(M1,on=['file','label'])
print('matched',len(D))
# check C2 pretraining excludes duplicates
S=pd.read_csv(SPLITS_SSR / 'hk_original_minus_kvasir.csv'); print('C2 pretrain split rows',len(S), S.columns.tolist()[:6])
rows=[]
for c,d in D.groupby('label'):
    for fl in [True,False]:
        x=d[d.flag==fl]
        if len(x): rows.append((c,fl,len(x),x.correct_1.mean(),x.correct_2.mean(),((x.correct_1)&(~x.correct_2)).sum(),((~x.correct_1)&(x.correct_2)).sum()))
T=pd.DataFrame(rows,columns=['class','flag','n','acc_C1','acc_C2','C1only','C2only']); T['chg']=T.acc_C2-T.acc_C1
print(T.round(3).to_string())
def did(d):
    s=[];w=[]
    for c,x in d.groupby('label'):
        f,o=x[x.flag],x[~x.flag]
        if len(f) and len(o):
            s.append((f.correct_2.mean()-f.correct_1.mean())-(o.correct_2.mean()-o.correct_1.mean())); w.append(len(f))
    return np.average(s,weights=w)
def gap(d,col):
    s=[];w=[]
    for c,x in d.groupby('label'):
        f,o=x[x.flag],x[~x.flag]
        if len(f) and len(o): s.append(f[col].mean()-o[col].mean()); w.append(len(f))
    return np.average(s,weights=w)
def boot(d,fn,B=2000,seed=0):
    rng=np.random.default_rng(seed); g=d.dup_group.values; ug=np.unique(g); idx={k:np.where(g==k)[0] for k in ug}; out=[]
    for _ in range(B):
        sel=np.concatenate([idx[k] for k in rng.choice(ug,len(ug))]); out.append(fn(d.iloc[sel]))
    return np.percentile(out,[2.5,97.5])
for name,d in [('all',D),('landmarks',D[D.label.isin(['normal-cecum','normal-pylorus','normal-z-line'])]),('excl esoph',D[D.label!='esophagitis'])]:
    g1=gap(d,'correct_1'); g2=gap(d,'correct_2'); dd=did(d)
    print(f'{name}: gap C1 {100*g1:.2f} {np.round(100*boot(d,lambda x:gap(x,"correct_1")),2)} | gap C2 {100*g2:.2f} {np.round(100*boot(d,lambda x:gap(x,"correct_2")),2)} | DiD {100*dd:.2f} {np.round(100*boot(d,did),2)}')
# key subsets
for lab,hk in [('normal-z-line','z-line'),('esophagitis','z-line'),('esophagitis','none'),('normal-cecum','cecum'),('normal-pylorus','pylorus')]:
    x=D[(D.label==lab)&(D.flag)&(D.hk_label==hk)]
    b=((x.correct_1)&(~x.correct_2)).sum(); c=((~x.correct_1)&(x.correct_2)).sum()
    p=stats.binomtest(min(b,c),b+c).pvalue if b+c else np.nan
    print(f'{lab} partner={hk}: n={len(x)} C1 {x.correct_1.mean():.3f} C2 {x.correct_2.mean():.3f} McNemar b={b} c={c} p={p:.3g}')
    if lab=='esophagitis': print('   C2 preds', x.pred_label_2.value_counts().to_dict())
for fl in [True,False]:
    x=D[D.flag==fl]; b=((x.correct_1)&(~x.correct_2)).sum(); c=((~x.correct_1)&(x.correct_2)).sum()
    print('flag',fl,'n',len(x),'C1 %.4f C2 %.4f'%(x.correct_1.mean(),x.correct_2.mean()),'b',b,'c',c,'p %.3g'%stats.binomtest(min(b,c),b+c).pvalue)
# fold-level
f1=pd.read_csv(f'{R}/summary/C1_kvasir_folds.csv'); f2=pd.read_csv(f'{R}/summary/C2_kvasir_folds.csv')
print('Welch acc',stats.ttest_ind(f1.accuracy_exact,f2.accuracy_exact,equal_var=False))
print('balanced acc all C1 %.2f C2 %.2f'%(100*D.groupby('label').correct_1.mean().mean(),100*D.groupby('label').correct_2.mean().mean()))
D.to_csv(OUT / 'ssr_c1c2_merged.csv',index=False)
