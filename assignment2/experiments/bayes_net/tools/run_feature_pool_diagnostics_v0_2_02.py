from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage, stats
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'experiments'/'bayes_net'/'v0_2'/'feature_pool_diagnostics'; VIZ=OUT/'visualizations'; OUT.mkdir(parents=True,exist_ok=True); VIZ.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'assignment2-data'/'assignment2-data'/'mnist')); from mnist_loader import load_mnist

def csvw(p, rows):
    if not rows:return
    with open(p,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def holes(mask):
    bg=~mask; lab,n=ndimage.label(bg,structure=np.array([[0,1,0],[1,1,1],[0,1,0]])); edge=np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]); keep=set(edge.tolist()); out=[]
    for k in range(1,n+1):
        if k not in keep: out.append(k)
    if not out:return 0,0.0,-1.0
    areas=np.bincount(lab.ravel())[out]; k=out[int(np.argmax(areas))]; rr,cc=np.where(lab==k); return len(out),float(areas.max()),float(rr.mean())
def base_features(X,thr=64):
    B=X>=thr; n=len(X); names=[]; vals=[]
    rows=[(0,14),(14,28)]; cols=[(0,9),(9,19),(19,28)]
    for i,(a,b) in enumerate(rows):
        for j,(c,d) in enumerate(cols): names.append(f'z2x3_{i+1}{j+1}_density'); vals.append(B[:,a:b,c:d].mean((1,2)))
    for i,(a,b) in enumerate([(0,9),(9,19),(19,28)]):
        for j,(c,d) in enumerate([(0,9),(9,19),(19,28)]): names.append(f'z3x3_{i+1}{j+1}_density'); vals.append(B[:,a:b,c:d].mean((1,2)))
    total=B.sum((1,2));
    for i,(a,b) in enumerate([(0,9),(9,19),(19,28)]):
        for j,(c,d) in enumerate([(0,9),(9,19),(19,28)]): names.append(f'z3x3_{i+1}{j+1}_relative'); vals.append(B[:,a:b,c:d].sum((1,2))/np.maximum(total,1))
    z=np.stack(vals,1); names += ['contrast_top_lr','contrast_diag','contrast_center_outer']; vals=[z[:,6]-z[:,8],z[:,6]+z[:,14]-z[:,8]-z[:,12],z[:,10]-np.delete(z[:,6:15],4,1).mean(1)]
    vals=np.column_stack([z,np.stack(vals,1)])
    geo=[]; top=[]; holes_v=[]
    for im in B:
        rr,cc=np.where(im)
        if not len(rr): geo.append([0,0,0,0,0]); holes_v.append([0,0,-1]); continue
        h=rr.max()-rr.min()+1; w=cc.max()-cc.min()+1; A=len(rr); hc,ha,hp=holes(im); geo.append([w/h,cc.mean()/27,rr.mean()/27,A/(w*h),A/784]); holes_v.append([hc,ha/(w*h),hp/(rr.max()-rr.min()+1)])
    vals=np.column_stack([vals,np.asarray(geo),np.asarray(holes_v)]); names += ['aspect_ratio','horizontal_centroid','vertical_centroid','bbox_fill','foreground_ratio','hole_count','largest_hole_bbox_ratio','largest_hole_vertical_position']
    # Sobel tangent orientation; scipy boundary mode is reflect, zero gradient gets uniform zero vector.
    dirs=[]
    for im in X.astype(float):
        gx=ndimage.sobel(im,axis=1,mode='reflect'); gy=ndimage.sobel(im,axis=0,mode='reflect'); mag=np.hypot(gx,gy); th=(np.arctan2(gy,gx)+np.pi/2)%np.pi; bins=np.floor((th+np.pi/8)/(np.pi/4)).astype(int)%4; out=[]
        for sl in (slice(None),slice(0,14),slice(14,28)):
            m=mag[sl]; q=bins[sl]; den=m.sum(); out.extend([(m[q==k].sum()/den if den else 0.0) for k in range(4)])
        dirs.append(out)
    vals=np.column_stack([vals,np.asarray(dirs)]); names += [f'{part}_{d}_gradient_share' for part in ('global','upper','lower') for d in ('horizontal','diagonal45','vertical','diagonal135')]
    # fixed scan lines: centers +/- one within each third.
    scan=[]
    def runs(v): return int(np.count_nonzero((v[1:]>0)&(v[:-1]==0)) + (v[0]>0))
    def longest(v):
        z=np.asarray(v,dtype=np.int8); best=cur=0
        for q in z:
            cur=cur+1 if q else 0; best=max(best,cur)
        return best
    for im in B:
        hs=[np.mean([runs(im[r,:]) for r in (4,5,6)]),np.mean([runs(im[r,:]) for r in (13,14,15)]),np.mean([runs(im[r,:]) for r in (22,23,24)])]
        vs=[np.mean([runs(im[:,c]) for c in (4,5,6)]),np.mean([runs(im[:,c]) for c in (13,14,15)]),np.mean([runs(im[:,c]) for c in (22,23,24)])]
        scan.append(hs+vs+[max(longest(im[r,:]) for r in range(28)),max(longest(im[:,c]) for c in range(28))])
    vals=np.column_stack([vals,np.asarray(scan)]); names += ['horizontal_runs_top','horizontal_runs_middle','horizontal_runs_bottom','vertical_runs_left','vertical_runs_middle','vertical_runs_right','longest_horizontal_run','longest_vertical_run']
    return names,vals
def mi(x,y,q=3):
    z=np.digitize(x,np.unique(np.quantile(x,np.linspace(0,1,q+1)[1:-1]))); tab=np.zeros((q,10))
    for a,b in zip(z,y):tab[min(a,q-1),b]+=1
    p=tab/tab.sum(); px=p.sum(1,keepdims=True); py=p.sum(0,keepdims=True); nz=p>0
    return float(np.sum(p[nz]*np.log2(p[nz]/(px@py)[nz])))
def main():
    X,y,_,_=load_mnist(str(ROOT/'assignment2-data'/'assignment2-data'/'mnist')); idx=np.load(ROOT/'assignment2-data'/'assignment2-data'/'mnist'/'splits'/'train_indices.npy'); X,y=X[idx],y[idx]
    # unit tests on synthetic images
    tests=[]
    ring=np.zeros((28,28),np.uint8); ring[7:21,7:21]=1; ring[9:19,9:19]=0
    two=ring.copy(); two[:,14:]=0; two2=np.zeros((28,28),np.uint8); two2[7:12,7:12]=1; two2[16:21,16:21]=1
    diag=np.eye(14,dtype=np.uint8); diag=np.pad(diag,((7,7),(7,7))); anti=np.fliplr(diag)
    seg=np.zeros((28,28),np.uint8); seg[5:8,3:8]=1; seg[5:8,18:23]=1; seg[19:22,10:18]=1
    cases=[('black',np.zeros((28,28),np.uint8)),('hline',np.pad(np.ones((2,12),np.uint8),((13,13),(8,8)))),('vline',np.pad(np.ones((12,2),np.uint8),((8,8),(13,13)))),('diag45',diag),('diag135',anti),('ring',ring),('two_rings',two2),('separated_segments',seg)]
    for label,im in cases:
        n,v=base_features(im[None]*255); tests.append({'case':label,'finite':bool(np.isfinite(v).all()),'feature_count':len(n)})
    names,V=base_features(X); assert len(names)==55 and np.isfinite(V).all()
    rows=[]
    for j,n in enumerate(names):
        x=V[:,j]; q=np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]); rows.append({'feature':n,'family':n.split('_')[0],'dtype':'categorical' if n in ('hole_count',) else 'continuous','min':float(q[0]),'max':float(q[-1]),'mean':float(x.mean()),'std':float(x.std()),'q01':float(q[1]),'q05':float(q[2]),'q25':float(q[3]),'median':float(q[4]),'q75':float(q[5]),'q95':float(q[6]),'q99':float(q[7]),'unique':int(len(np.unique(x))),'zero_fraction':float(np.mean(x==0)),'mi_q3':mi(x,y,3)})
    csvw(OUT/'feature_statistics.csv',rows)
    # Spearman on a deterministic 12k subset, plus total-ink relation.
    ss=np.arange(0,len(X),max(1,len(X)//12000)); R=stats.spearmanr(V[ss]).statistic; red=[]
    for i in range(55):
        for j in range(i+1,55):
            if abs(R[i,j])>=.85:red.append({'feature_a':names[i],'feature_b':names[j],'spearman':float(R[i,j])})
    csvw(OUT/'feature_redundancy.csv',red)
    # T64/T128 stability on stratified fixed 5000 subset.
    rng=np.random.default_rng(2024591037); take=np.r_[*[rng.choice(np.flatnonzero(y==c),500,replace=False) for c in range(10)]]; _,V128=base_features(X[take],128); st=[]
    for j,n in enumerate(names): st.append({'feature':n,'pearson_T64_T128':float(np.corrcoef(V[take,j],V128[:,j])[0,1]) if V[take,j].std() and V128[:,j].std() else 1.0,'mean_abs_change':float(np.mean(np.abs(V[take,j]-V128[:,j]))),'zero_fraction_T64':float(np.mean(V[take,j]==0)),'zero_fraction_T128':float(np.mean(V128[:,j]==0))})
    csvw(OUT/'feature_stability.csv',st)
    np.savez_compressed(OUT/'feature_matrix.npz',sample_index=idx,labels=y,feature_names=np.array(names),values=V)
    # finite supervised exploratory diagnostic: fold-train quantile reference and OOF MI; no model training.
    folds=np.arange(len(y))%3; d=[]
    for j,n in enumerate(names):
        if n in ('hole_count','largest_hole_vertical_position'):continue
        for q in (2,3,4):
            mis=[]; cuts=[]
            for f in range(3):
                tr=folds!=f; te=folds==f; cp=np.quantile(V[tr,j],np.linspace(0,1,q+1)[1:-1]); cuts.append(cp.tolist()); z=np.digitize(V[te,j],cp); tab=np.zeros((q,10))
                for a,b in zip(z,y[te]):tab[min(a,q-1),b]+=1
                p=tab/tab.sum(); px=p.sum(1,keepdims=True); py=p.sum(0,keepdims=True); nz=p>0; mis.append(float(np.sum(p[nz]*np.log2(p[nz]/(px@py)[nz]))))
            d.append({'feature':n,'q':q,'method':'train_fold_quantile_reference','fold_mi_mean':float(np.mean(mis)),'fold_mi_std':float(np.std(mis)),'fold_cutpoints':json.dumps(cuts)})
    csvw(OUT/'discretization_diagnostics.csv',d)
    # small visual set
    order=np.argsort([r['mi_q3'] for r in rows])[-12:]; fig,ax=plt.subplots(3,4,figsize=(12,8));
    for a,j in zip(ax.ravel(),order):
        for c in range(10): a.hist(V[y==c,j],bins=20,alpha=.25,label=str(c))
        a.set_title(names[j],fontsize=8); a.tick_params(labelsize=7)
    ax[0,0].legend(fontsize=6); fig.tight_layout(); fig.savefig(VIZ/'top_mi_distributions.png',dpi=150); plt.close(fig)
    cfg={'dataset':'official MNIST train subset only','samples':54000,'threshold_binary':64,'sobel_source':'raw grayscale; scipy ndimage.sobel mode=reflect','feature_count':55,'seed':2024591037,'no_model_training':True,'no_dag_change':True,'matrix_sample_index':'feature_matrix.npz'}; (OUT/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    summary={'feature_count':55,'families':{'spatial':27,'geometry':5,'direction':12,'topology':3,'scan_structure':8},'finite':True,'unit_tests':tests,'threshold_subset_n':5000,'supervised_diagnostic':'fold-wise quantile reference only; no classifier trained','highest_mi_features':[names[j] for j in order[::-1][:8]],'redundant_pairs_ge_abs_spearman_085':len(red)}; (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
