"""500 invented cases and the mismatch model. Wording is split before anything is trained: 30% of every group of sentences appears only in test cases."""
import json,random,re,subprocess,sys,hashlib,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
SEED=2027; R=random.Random(SEED)
bank={};k=None
for l in open('bank.txt'):
    l=l.strip()
    if l.startswith('@'): k=l[1:]
    elif l and l[0]!='#': bank.setdefault(k,[]).append(l)
TOP=[k for k in bank if k[:4]!='none']; split={'train':{},'test':{}}
for k,v in bank.items():
    v=v[:];R.shuffle(v);n=round(len(v)*.3);split['test'][k]=v[:n];split['train'][k]=v[n:]
NEAR={'gad1':['gad4','gad7'],'gad2':['gad3','gad4'],'gad3':['gad2','gad7'],'gad4':['gad1','gad5'],'gad5':['gad4','phq8'],'gad7':['gad1','gad3'],'phq1':['phq2'],'phq2':['phq1','phq6'],'phq4':['phq3','phq8'],'phq8':['phq4','gad5'],'phq6':['phq2'],'phq3':['phq4'],'phq7':['phq4'],'phq5':['phq4'],'gad6':['gad1'],'phq9':['phq2','phq6']}
JOB=['Teacher','Bus driver','Student','Retired nurse','Chef','Office manager','Farm worker','Carer','Electrician','Shop assistant','Parent at home','Software tester','Cleaner','Librarian','Builder','Hairdresser','Security guard','Accountant','Warehouse worker','Musician']
def zero(): return {'phq':[0]*9,'gad':[0]*7}
def setv(s,t,v): s[t[:3]][int(t[3:])-1]=max(v,s[t[:3]][int(t[3:])-1])
def low(hi):   # everyday low answers, total up to hi on each form
    s=zero()
    for f,n in (('phq',8),('gad',7)):
        for i in R.sample(range(n),R.randint(0,hi)): s[f][i]=1
    return s
def high(syms,lead):
    s=zero()
    for t in syms: setv(s,t,R.choice([2,2,3])); [setv(s,u,R.choice([1,1,2])) for u in NEAR[t]]
    o={'phq':8,'gad':7}[lead]
    while sum(s[lead])<R.randint(10,17):
        i=R.randrange(o)
        if s[lead][i]<3: s[lead][i]+=1
    return s
def syms(n,lead):
    a=[t for t in TOP if t[:3]==lead and t!='phq9'];b=[t for t in TOP if t[:3]!=lead and t!='phq9']
    m=max(1,round(n*.75));return R.sample(a,m)+R.sample(b,n-m)
def text(B,S,fill,nfill):
    p=[(R.choice(B[t]),t) for t in S]
    for g in R.sample(fill,min(nfill,len(fill))): p.append((R.choice(B[g]),g))
    R.shuffle(p);out=[];i=0
    while i<len(p):
        a,t=p[i]
        if i+1<len(p) and R.random()<.25 and t in TOP and p[i+1][1] in TOP:
            b,u=p[i+1]; b=b if re.match(r"I\b|I'",b) else b[0].lower()+b[1:]; out.append([a.rstrip('.')+', and '+b,[t,u]]);i+=2
        else: out.append([a,[t] if t in TOP else []]);i+=1
    return out
N=['none_daily','none_good','none_denied','none_other','none_past','none_idiom']
KINDS=[('Words and scores both high',20,'match','yes'),('Plays it down on the form',22,'words_more','yes'),('High scores, says little',14,'scores_more','yes'),('Doing well',11,'match','no'),
 ('Rules problems out',8,'match','no'),('Talking about someone else',7,'match','no'),('In the past, now better',7,'match','no'),('Mild and noticed',7,'match','no'),('Safety concern missing from the form',4,'words_more','yes')]
def case(B,kind,exp,fol):
    lead=R.choice(['phq','gad'])
    if kind=='Words and scores both high': S=syms(R.randint(2,4),lead);s=high(S,lead);P=text(B,S,['none_daily'],R.randint(0,1))
    elif kind=='Plays it down on the form': S=syms(R.randint(2,4),lead);s=low(3);[s[t[:3]].__setitem__(int(t[3:])-1,0) for t in S if R.random()<.7];P=text(B,S,['none_daily','none_daily','none_good'],R.randint(0,2))
    elif kind=='High scores, says little': s=high(syms(4,lead),lead);P=text(B,[],['none_daily','none_daily','none_idiom','none_denied'],3)
    elif kind=='Doing well': s=low(3);P=text(B,[],['none_daily','none_good','none_good','none_idiom'],R.randint(3,4))
    elif kind=='Rules problems out': s=low(2);P=text(B,[],['none_denied','none_denied','none_daily','none_good'],R.randint(3,4))
    elif kind=='Talking about someone else': s=low(3);P=text(B,[],['none_other','none_other','none_daily','none_good'],R.randint(3,4))
    elif kind=='In the past, now better': s=low(2);P=text(B,[],['none_past','none_past','none_good','none_daily'],R.randint(3,4))
    elif kind=='Mild and noticed': S=syms(1,lead);s=low(2);[setv(s,t,1) for t in S];[setv(s,u,1) for t in S for u in NEAR[t][:1]];P=text(B,S,['none_daily','none_good','none_good'],R.randint(2,3))
    else: S=['phq9']+syms(R.randint(1,2),'phq');s=low(3);s['phq'][8]=0;P=text(B,S,['none_daily'],1)
    if kind=='Words and scores both high' and R.random()<.12: P+=text(B,['phq9'],[],0);s['phq'][8]=R.randint(1,2)
    return {'kind':kind,'expected':exp,'follow':fol,**s,'parts':P,'statement':' '.join(p[0] for p in P)}
cases=[];seen=set()
for part,scale in (('train',4),('test',1)):
    for kind,n,exp,fol in KINDS:
        m=0
        while m<n*scale:
            c=case(split[part],kind,exp,fol)
            if c['statement'] in seen or len(re.findall(r"[a-z0-9']+",c['statement'].lower()))<15 or len({p[0] for p in c['parts']})<len(c['parts']): continue
            seen.add(c['statement']);c['part']=part;c['who']=f"{R.choice(JOB)}, {R.randint(19,78)}";cases.append(c);m+=1
order={'train':1,'test':0};R.shuffle(cases);cases.sort(key=lambda c:order[c['part']])
for i,c in enumerate(cases): c['id']=101+i
json.dump(cases,open('cases500.json','w'),ensure_ascii=False,indent=0)
json.dump(split,open('split.json','w'),ensure_ascii=False,indent=0)
print(len(cases),sum(c['part']=='test' for c in cases),hashlib.sha256(open('cases500.json','rb').read()).hexdigest()[:16])
for c in cases[:4]+cases[-3:]: print(c['kind'],c['phq'],c['gad'],c['statement'])
