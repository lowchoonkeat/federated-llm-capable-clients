import sys,numpy as np,pandas as pd,re
from sklearn.metrics import mutual_info_score as mi,f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.preprocessing import OrdinalEncoder
sys.path.insert(0,sys.argv[1])
d=pd.read_csv(sys.argv[1]+'/dataset/clean_budgetwise.csv')
import utils.experiment_data as ed
f=[n for n in dir(ed) if 'categ' in n.lower() or 'normal' in n.lower() or 'canon' in n.lower()];print(f)
m={'fo':'Food','re':'Rent','rn':'Rent','tr':'Travel','ut':'Utilities','en':'Entertainment','ed':'Education','he':'Health','sa':None,'ot':'Other','mi':'Other','fr':'Freelance','in':'Investment','bo':'Bonus'}
def c(x):
    x=str(x).lower().strip()
    if x.startswith('sal'):return 'Salary'
    if x.startswith('sav'):return 'Savings'
    return m[x[:2]]
y=pd.Series(d.category.map(c).to_numpy(dtype=object));print(y.value_counts().to_dict())
rng=np.random.default_rng(0)
for col in ['notes','payment_mode','location','transaction_type','user_id']:
    v=d[col].fillna('NA').astype(str);o=mi(v,y);p=[mi(v,rng.permutation(y)) for _ in range(500)]
    print(col,'MI=%.4f null=%.4f+-%.4f p=%.4f'%(o,np.mean(p),np.std(p),(1+sum(q>=o for q in p))/501))
X=OrdinalEncoder().fit_transform(d[['notes','payment_mode','location','transaction_type','user_id']].fillna('NA').astype(str));X=np.c_[X,d.amount.fillna(0)]
cv=StratifiedKFold(5,shuffle=True,random_state=0)
for name,yy in [('real',y.to_numpy(dtype=object)),('shuffled',rng.permutation(y.to_numpy(dtype=object)))]:
    q=cross_val_predict(RandomForestClassifier(300,min_samples_leaf=3,class_weight='balanced',n_jobs=-1,random_state=0),X,yy,cv=cv)
    print(name,'macroF1 %.4f acc %.4f'%(f1_score(yy,q,average='macro'),(yy==q).mean()))
print('majority',y.value_counts(normalize=True).max())
print(pd.crosstab(d.transaction_type,y))
