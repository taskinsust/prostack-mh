"""Trains the mismatch model on the 400 training cases only. All choices are made by cross-validation inside them."""
import json,subprocess,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,GroupKFold
C=[c for c in json.load(open('cases500.json')) if c['part']=='train']; sp=json.load(open('split.json'))['train']
TOP=[k for k in sp if k[:4]!='none']
S={}                                   # every training sentence, alone and as joined in cases
for k,v in sp.items():
    for t in v: S[t]=[k] if k in TOP else []
EX=[l.strip().split('|') for l in open('extra_train.txt') if l.strip() and l[0]!='#']
for a,t in EX: S[t]=[q for q in a.split(',') if q]
for c in C:
    for t,l in c['parts']: S[t]=l
X=list(S); node=lambda f: json.loads(subprocess.run(['node',f],input=json.dumps(X),capture_output=True,text=True,check=True).stdout)
F=np.hstack([np.array([o['v'] for o in node('embed_cli.js')]),np.array(node('cues_cli.js'),float)*.35])
Y=np.array([[t in S[x] for t in TOP] for x in X],int); A=Y.max(1); ix={x:i for i,x in enumerate(X)}
# folds keep a sentence and every joined version of it together
par={t:i for i,t in enumerate([t for v in sp.values() for t in v]+[t for _,t in EX])}; root=list(range(len(par)))
def find(i):
    while root[i]!=i:i=root[i]
    return i
low={t.rstrip('.').lower():i for t,i in par.items()}
owner=[]
for x in X:
    if x in par: owner.append(par[x]);continue
    hit=[i for t,i in low.items() if t in x.lower()]; owner.append(hit[0])
owner=np.array(owner); rng=np.random.RandomState(1); fo=rng.permutation(len(par))%6; fold=fo[owner]
lr=lambda C,w='balanced':LogisticRegression(C=C,max_iter=4000,class_weight=w)
def oof(C,y,w):
    p=np.zeros(len(X))
    for f in range(6):
        tr=fold!=f; p[~tr]=lr(C,w).fit(F[tr],y[tr]).predict_proba(F[~tr])[:,1]
    return p
from sklearn.metrics import average_precision_score,roc_auc_score
best=max((np.mean([average_precision_score(Y[:,j],oof(c,Y[:,j],None)) for j in range(16)]),c) for c in (3,10,30)); ba=max((roc_auc_score(A,oof(c,A,'balanced')),c) for c in (1,3,10,30)); print('topic',best,'any',ba)
P=np.column_stack([oof(best[1],Y[:,j],None) for j in range(16)]); Q=oof(ba[1],A,'balanced')
R9=TOP.index('phq9'); P[:,R9]=oof(3,Y[:,R9],'balanced')
print('any: found',(Q[A==1]>=.5).mean().round(3),'false',(Q[A==0]>=.5).mean().round(3))
def feat(c):
    i=[ix[t] for t,_ in c['parts']]; p=P[i];q=Q[i];z=s=r=0
    for k,t in enumerate(TOP):
        m=p[:,k].max(); v=c[t[:3]][int(t[3:])-1]
        if t=='phq9': r=0 if v else m
        elif v: s+=m
        else: z+=m
    a,b=sum(c['phq']),sum(c['gad']); return [z,s,q.sum(),q.max(),q.mean(),a/10,b/10,max(a,b)/10,r]
G=np.array([feat(c) for c in C]); y=np.array([c['expected'] for c in C]); CL=sorted(set(y)); D=np.zeros((len(C),3)); kf=list(StratifiedKFold(5,shuffle=True,random_state=1).split(G,y))
bd=None
for c_ in (.3,1,3,10):
    d=np.zeros((len(C),3))
    for tr,te in kf: d[te]=lr(c_,None).fit(G[tr],y[tr]).predict_proba(G[te])
    ll=-np.log(d[np.arange(len(y)),[CL.index(v) for v in y]]).mean()
    if bd is None or ll<bd[0]: bd=(ll,c_,d)
D=bd[2]; pred=np.array(CL)[D.argmax(1)]; conf=D.max(1); print('case C',bd[1],'cv accuracy',(pred==y).mean())
limit=next((t for t in np.arange(.4,1,.01) if (pred==y)[conf>=t].mean()>=.98),.9); print('limit',round(float(limit),2),'accepted',(conf>=limit).mean())
yes,no=P[Y[:,R9]==1,R9],P[Y[:,R9]==0,R9]
for t in (.1,.2,.3,.4,.5,.6): print('safety',t,'found',(yes>=t).mean().round(2),'false',(no>=t).mean().round(3))
sf=next(t for t in np.arange(.05,1,.01) if (no>=t).mean()<=.03); print('safety limit',sf,'found',(yes>=sf).mean())
E=F[:,:384]; W=E@E.T; W[owner[:,None]==owner[None]]=0; near=W.max(1); fam=float(np.quantile(near,.05)); print('familiar limit',fam)
base=[k for k,x in enumerate(X) if x in par]
row=lambda m:[round(float(v),4) for v in [*m.coef_[0],m.intercept_[0]]]
fin=lr(bd[1],None).fit(G,y)
json.dump({'version':'0.3','topics':TOP,'classes':list(fin.classes_),'limit':round(float(limit),2),'safety':round(float(sf),2),'familiar':round(fam,3),'known':[[int(round(v*127)) for v in E[k]] for k in base],'topic':[row((lr(3) if j==R9 else lr(best[1],None)).fit(F,Y[:,j])) for j in range(16)],'any':row(lr(ba[1]).fit(F,A)),
 'decide':[[round(float(v),4) for v in [*w,b]] for w,b in zip(fin.coef_,fin.intercept_)],'cv':{'accuracy':float((pred==y).mean()),'cases':len(C),'accepted':int((conf>=limit).sum()),'accuracy_accepted':float((pred==y)[conf>=limit].mean())}},open('../site/learned.json','w'),separators=(',',':'))
