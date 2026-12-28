"""独立重算 results_distill 的判定（不导入 distill*.py 或 control*.py）。"""
import json, csv
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R='results_distill/'; K=15; B=10000
s=json.load(open(R+'selected.json')); sel=s['selected']; w=s['weights']
FU={'FUSE-FED':('FED-COT','COT128'),'FUSE-LOCAL':('LOCAL-COT','COT128'),'FUSE-ZERO':('FED-ZERO','ZERO')}
# 由 dev_scores 重新选设置
for m in sel:
    b=min((r for r in s['dev_scores'] if r['method']==m),key=lambda r:(-r['f1'],r['rounds'],r['lr']))
    assert (b['lr'],b['rounds'])==(sel[m]['lr'],sel[m]['rounds']),m
for m in w:
    b=min((r for r in s['dev_fuse_scores'] if r['method']==m),key=lambda r:(-r['f1'],r['w']!=.5)); assert b['w']==w[m]
T=[];brand=[]
for t in ('lt_k1','lt_k2'):
    d=pd.read_csv(f'{R}tables/{t}.csv',keep_default_na=False); cl=sorted(d.label.unique()); assert len(cl)==K
    y=d.label.map(cl.index).to_numpy(); n=len(y); P={}
    llm={k:np.load(f'{R}llm/{t}_{k}.npz')['probs'].astype(float) for k in('ZERO','COT128')}
    P['LLM-ZERO']=np.array([[llm['ZERO'].argmax(1)]]*3); P['LLM-COT']=np.array([[llm['COT128'].argmax(1)]]*3)
    pr={}; g=d.group.to_numpy()
    for m in sel:
        reps=[]
        for r in range(3):
            full=None; fold=np.full(n,-1)
            for f in range(5):
                z=np.load(f'{R}preds/judge_{t}_{m}_f{f}_r{r}.npz'); p=z[f"probs{sel[m]['rounds']}"].astype(float)
                if p.ndim==2:p=p[None]
                if full is None: full=np.full((len(p),n,K),np.nan)
                assert (fold[z['idx']]==-1).all(); fold[z['idx']]=f; full[:,z['idx']]=p
            assert (fold>=0).all() and not np.isnan(full).any()
            assert pd.Series(fold).groupby(g).nunique().max()==1   # 商户组不跨折
            if m=='FED-COT' and r==0:
                b=d.text.str.replace(r'^\[\w+\]\s*','',regex=True).str.split().str[0].to_numpy()
                brand.append(np.mean([x in set(b[fold!=f]) for f in range(5) for x in b[fold==f]]) if n<100 else
                  np.concatenate([np.isin(b[fold==f],b[fold!=f]) for f in range(5)]).mean())
            reps.append(full)
        pr[m]=np.stack(reps); P[m]=pr[m].argmax(-1)
    for m,(b_,l) in FU.items():
        lp=w[m]*np.log(np.clip(pr[b_],1e-30,None))+(1-w[m])*np.log(np.clip(llm[l],1e-30,None)); P[m]=lp.argmax(-1)
    T.append((y,g,P))
f1={m:np.array([[np.mean([f1_score(y,u,labels=range(K),average='macro',zero_division=0) for u in rep]) for rep in P[m]] for y,g,P in T]) for m in T[0][2]}
acc={m:np.mean([(P[m]==y).mean() for y,g,P in T]) for m in f1}
rows=list(csv.DictReader(open(R+'summary.csv',encoding='utf8'))); mx=0
for r in rows:
    if r['kind'].startswith('method_rep'):
        mx=max(mx,abs(float(r['macro_f1'])-f1[r['name']][['lt_k1','lt_k2'].index(r['table']),int(r['kind'][-1])]))
print('F1 最大差异',mx)
for m in f1: print(f"{m:11s} F1 {f1[m].mean():.4f} (k1 {f1[m][0].mean():.4f} k2 {f1[m][1].mean():.4f}) acc {acc[m]:.4f}")
H=[('H1','FED-COT','LLM-COT'),('H2','FUSE-FED','LLM-COT'),('H3','FED-COT','LOCAL-COT'),('H4','FED-COT','FED-ZERO'),('H5','FUSE-FED','FUSE-LOCAL')]
def stats(y,g,p):
    u,gi=np.unique(g,return_inverse=True); G=len(u); q=p.reshape(-1,len(y)); U=len(q)
    sup=np.zeros((G,K));np.add.at(sup,(gi,y),1); tp=np.zeros((G,U,K));c=np.zeros((G,U,K))
    for j in range(U):
        np.add.at(c,(gi,j,q[j]),1); h=q[j]==y; np.add.at(tp,(gi[h],j,y[h]),1)
    return sup,tp.reshape(G,-1),c.reshape(G,-1)
def F(tp,c,sup):
    n=len(tp);tp=tp.reshape(n,-1,K);d=c.reshape(n,-1,K)+sup[:,None]; return np.where(d>0,2*tp/np.maximum(d,1e-9),0).mean((1,2))
rng=np.random.default_rng(99)   # 有意用不同种子
WW=[];SS=[]
for y,g,P in T:
    u,first=np.unique(g,return_index=True); c=y[first]; W=np.zeros((B,len(u)))
    for k in range(K):
        ix=np.flatnonzero(c==k); W[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=B)
    WW.append(W); SS.append((rng.random((B,len(u)))<.5).astype(float))
res={}
for h,a,b in H:
    bt=pm=ob=0
    for (y,g,P),W,S in zip(T,WW,SS):
        A,Bp=P[a],P[b]; sh=(3,max(A.shape[1],Bp.shape[1]),len(y))
        sup,ta,ca=stats(y,g,np.broadcast_to(A,sh)); _,tb,cb=stats(y,g,np.broadcast_to(Bp,sh))
        bt=bt+(F(W@ta,W@ca,W@sup)-F(W@tb,W@cb,W@sup))/2
        ss=sup.sum(0)[None]; ob+=(F(ta.sum(0)[None],ca.sum(0)[None],ss)-F(tb.sum(0)[None],cb.sum(0)[None],ss))[0]/2
        dt,dc=S@(tb-ta),S@(cb-ca)
        pm=pm+(F(ta.sum(0)+dt,ca.sum(0)+dc,ss)-F(tb.sum(0)-dt,cb.sum(0)-dc,ss))/2
    res[h]=[ob,*np.quantile(bt,[.025,.975]),((abs(pm)>=abs(ob)-1e-12).sum()+1)/(B+1),(f1[a]-f1[b]).mean(1)]
o=sorted((res[h][3],h) for h in('H2','H3','H4','H5')); m=0;holm={}
for i,(p,h) in enumerate(o): m=max(m,min(1,p*(4-i))); holm[h]=m
for h,a,b in H:
    d,lo,hi,p,per=res[h]; r=[x for x in rows if x['name']==h][0]
    ok=(lo>-.02 and per.min()>-.02) if h=='H1' else (d>={'H2':.01,'H3':.02,'H4':.02,'H5':.01}[h] and lo>0 and holm[h]<.05 and per.min()>0)
    print(h,f"{a}-{b} {d:+.4f} [{lo:+.4f},{hi:+.4f}] p {p:.4f} holm {holm.get(h,-1):.4f} 两表 {per.round(4)} -> {ok} | 报告 {float(r['diff']):+.4f} [{float(r['ci_lo']):+.4f},{float(r['ci_hi']):+.4f}] holm {r['holm_p']} {r['passed']}")
print('测试行首词(近似品牌)也出现在训练折的比例',np.round(brand,3))
