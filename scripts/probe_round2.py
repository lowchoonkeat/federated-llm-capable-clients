"""Round-2 probe on the D2 table: which label-free signals raise LLM label quality? Truth only scores."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import f1_score
from src import data as D
from src.llm import LLM, Encoder, label_prompt, note_prompt
data,o=D.load("d2",100); r=data.train; y=o._Oracle__y_train; C=len(data.classes)
llm=LLM("qwen3"); P=[label_prompt(data.classes,t,a,d) for t,a,d in zip(r.text,r.amount,r.direction)]
z=llm.label_probs(P,C); notes=llm.notes([note_prompt(t) for t in r.text])
i=np.random.default_rng(0).choice(len(y),12,False)
for j in i: print(r.text[j],"|",notes[j],"|",data.classes[z[j].argmax()],"| truth",data.classes[y[j]])
def rep(n,p):
    q=p.argmax(1); print(f"{n:34s} acc {np.mean(q==y):.3f} F1 {f1_score(y,q,average='macro',zero_division=0):.3f} top share {np.bincount(q,minlength=C).max()/len(q):.2f}",flush=True); return q
def cal(p,it=50,temp=1.0):     # label-free: rescale so mean prediction moves toward uniform/half-way
    w=np.ones(C); l=p**temp
    for _ in range(it):
        q=l*w; q/=q.sum(1,keepdims=True); w*=((1/C)/np.clip(q.mean(0),1e-6,None))**0.5
    return q
a=rep("zero-shot",z)
P2=[label_prompt(data.classes,f"{t} (merchant purpose: {n})" if n else t,m,d) for t,n,m,d in zip(r.text,notes,r.amount,r.direction)]
zn=llm.label_probs(P2,C); b=rep("note in prompt",zn)
rep("mean(zero-shot, note)",z+zn); rep("geo mean",np.sqrt(z*zn))
s=np.clip(z,1e-4,1); print("mean max prob",z.max(1).mean())
rep("divide by mean prediction",s/s.mean(0)); rep("sqrt prior divide",s/np.sqrt(s.mean(0)))
ag=a==b; print("agree share",ag.mean(),"acc when agree",(a==y)[ag].mean(),"disagree: zs",(a==y)[~ag].mean(),"note",(b==y)[~ag].mean())
print("oracle either",((a==y)|(b==y)).mean())
