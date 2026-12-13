"""Anatomy of the residual esophagitis/Z-line errors of the four architectures (S-group, out-of-fold; Table 12 and Sect. Anatomy of the Residual Errors).
Run: python analysis/09_error_anatomy.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import pandas as pd, numpy as np, json
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=RES_PROTOCOLS
ARCH=['resnet50','efficientnet_b0','convnext_tiny','dinov2_s14_lora']
cl=json.load(open(SPLITS_PROTOCOLS/'kv2_grouped_classes.json')); print(cl)
E,Z=cl.index('esophagitis'),cl.index('normal-z-line')
P={}
for a in ARCH:
    d=pd.concat([pd.read_csv(R/f'runs/kv2_grouped__{a}__f{k}/preds_test.csv').assign(fold=k) for k in range(5)])
    d['file']=d.path.map(lambda s:Path(s).name); P[a]=d.set_index('path')
base=P[ARCH[0]][['label','dup_group','y','fold']].copy()
for a in ARCH: base[a]=P[a].loc[base.index,'pred']
base['n_wrong']=sum((base[a]!=base.y).astype(int) for a in ARCH)
print('images',len(base))
# share of errors that are E/Z confusions (pooled over archs)
tot=ez=0
for a in ARCH:
    w=base[base[a]!=base.y]; tot+=len(w); ez+=((w.y.isin([E,Z]))&(w[a].isin([E,Z]))).sum()
print('E/Z share of errors %.1f%% (%d/%d)'%(100*ez/tot,ez,tot))
# cross-dataset partner labels: one-to-one groups
G=pd.read_csv(GROUPS)
cnt=G.groupby('dup_group').dataset.value_counts().unstack(fill_value=0)
one=cnt[(cnt.get('kvasir_v2',0)==1)&(cnt.get('hyperkvasir',0)==1)&(cnt.sum(1)==2)].index
hk=G[(G.dataset=='hyperkvasir')&G.dup_group.isin(one)].set_index('dup_group').label
base['hk_label']=base.dup_group.map(hk)
ez_img=base[base.y.isin([E,Z])].copy()
print('E/Z images',len(ez_img),'with partner',ez_img.hk_label.notna().sum())
print(ez_img.n_wrong.value_counts().sort_index().to_string())
def sub(name,m):
    x=ez_img[m]; return dict(subgroup=name,n=len(x),ge3=int((x.n_wrong>=3).sum()),all4=int((x.n_wrong==4).sum()))
rows=[sub('Esophagitis → esophagitis grade A',(ez_img.y==E)&(ez_img.hk_label=='esophagitis-a')),
      sub('Esophagitis → esophagitis grades B–D',(ez_img.y==E)&(ez_img.hk_label=='esophagitis-b-d')),
      sub('Normal Z-line → Z-line',(ez_img.y==Z)&(ez_img.hk_label=='z-line')),
      sub('Esophagitis → Z-line (disagreement)',(ez_img.y==E)&(ez_img.hk_label=='z-line')),
      sub('Normal Z-line → esophagitis (disagreement)',(ez_img.y==Z)&(ez_img.hk_label.isin(['esophagitis-a','esophagitis-b-d']))),
      sub('No one-to-one partner',ez_img.hk_label.isna())]
T=pd.DataFrame(rows); T['pct_ge3']=(100*T.ge3/T.n).round(1); print(T.to_string())
T.to_csv(OUT/'error_anatomy_table12.csv',index=False)
print('other partner labels', ez_img[ez_img.hk_label.notna()&~ez_img.hk_label.isin(['esophagitis-a','esophagitis-b-d','z-line'])].hk_label.value_counts().to_dict())
dis=((ez_img.y==E)&(ez_img.hk_label=='z-line'))|((ez_img.y==Z)&ez_img.hk_label.isin(['esophagitis-a','esophagitis-b-d']))
ez_img['dis']=dis
# per-architecture error on disagreement images & E/Z error with/without them
for a in ARCH:
    w=ez_img[a]!=ez_img.y
    print(a,'dis wrong %d/%d'%(w[dis].sum(),dis.sum()),'EZ err %.1f%% -> %.1f%% excl dis'%(100*w.mean(),100*w[~dis].mean()))
# confidence on DINOv2-LoRA
d=P['dinov2_s14_lora'].loc[ez_img.index]; pr=d[[f'prob_{i}' for i in range(8)]].values
wrongp=pr[np.arange(len(pr)),d.pred.values]; mis=(d.pred!=d.y).values
pers=(ez_img.n_wrong>=3).values
print('mean prob of predicted (wrong) class, persistent errors: %.2f'%wrongp[mis&pers].mean())
marg=np.abs(pr[:,E]-pr[:,Z]); print('median margin mis %.2f correct %.2f'%(np.median(marg[mis]),np.median(marg[~mis])))
# consensus E/Z AUROC and sensitivities (DINOv2-LoRA and all archs)
cons=ez_img[~dis]
for a in ARCH:
    dd=P[a].loc[cons.index]; s=dd[f'prob_{E}']/(dd[f'prob_{E}']+dd[f'prob_{Z}'])
    auc=roc_auc_score((cons.y==E).astype(int),s)
    gA=cons[(cons.y==E)&(cons.hk_label=='esophagitis-a')]; gB=cons[(cons.y==E)&(cons.hk_label=='esophagitis-b-d')]; zz=cons[cons.y==Z]
    sens=lambda x:(P[a].loc[x.index,'pred']==x.y).mean()
    print(a,'consensus n',len(cons),'AUROC %.3f'%auc,'sensA %.3f (n=%d) sensBD %.3f (n=%d) sensZ %.3f (n=%d)'%(sens(gA),len(gA),sens(gB),len(gB),sens(zz),len(zz)))
ez_img.to_csv(OUT/'ez_images.csv')
# figure data
vc=ez_img.n_wrong.value_counts().reindex(range(5),fill_value=0); vc.to_csv(OUT/'ez_nwrong_counts.csv')

# ---- HK8 external test (models trained on Kvasir-v2 under S-group, 4 architectures x 5 fold models) ----
H = pd.concat([pd.read_csv(R / f'runs/kv2_grouped__{a}__f{k}/preds_hk8.csv').assign(arch=a, fold=k) for a in ARCH for k in range(5)])
keep = ['esophagitis-a', 'esophagitis-b-d', 'z-line']
err = H[H.label.isin(keep)].groupby('label').apply(lambda x: 100 * (x.y != x.pred).mean()).round(1)
print('HK8-leaky per-class error %, mean over 4 architectures x 5 folds:', err.to_dict(),
      'n per model:', (H[H.label.isin(keep)].groupby('label').size() / 20).astype(int).to_dict())
S = H[H.strict & (H.arch == 'dinov2_s14_lora') & H.label.isin(keep)]
sens = S.groupby('label').apply(lambda x: (x.y == x.pred).mean()).round(3)
print('HK8-strict sensitivity, DINOv2-LoRA averaged over its five fold models:', sens.to_dict(),
      'n:', (S.groupby('label').size() / 5).astype(int).to_dict())
