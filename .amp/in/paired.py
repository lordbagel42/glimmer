import re
from math import comb
R={}
for w in ('w1','w2','w3','w4'):
    cur=None
    for l in open(f'.amp/in/logs/{w}-facts.err',errors='replace'):
        m=re.match(r'\[(\S+) @(\d+) end (\d+) (ok|MISS)\] (.*)',l)
        if m:
            c,L,e,g,q=m.groups(); k=0 if q.startswith('The access') else 1 if 'In which building' in q else 2
            R.setdefault((c,int(L)),{}).setdefault(int(e),set()).add((k,g=='ok'))
R={c:{e:next(iter(v)) for e,v in d.items() if len(v)==1 or print('unstable',c,e)} for c,d in R.items()}
def p(b,c): n=b+c; return 1.0 if n==0 else min(1,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
for L in (131072,250000):
    D=R['dense',L]; print(L,'dense total',sum(v[1] for v in D.values()),'/',len(D))
    for c in ('qsa-2048:0','qsa-4096:0','qsa-2048:12288','qsa-4096:12288'):
        Q=R[c,L]; o=[]
        for k in (0,1,2,None):
            E=[e for e in D if k is None or D[e][0]==k]; b=sum(D[e][1] and not Q[e][1] for e in E); g=sum(Q[e][1] and not D[e][1] for e in E)
            o.append(f"{sum(Q[e][1] for e in E)}/{len(E)} (lost {b}, won {g}, p={p(b,g):.3f})")
        print('  ',c,' | '.join(o))
print('right answers at 250K by distance of the fact from the end')
for c in ('dense','qsa-2048:0','qsa-4096:0','qsa-2048:12288','qsa-4096:12288'):
    Q=R[c,250000]; print('  ',c,[f"{sum(v[1] for e,v in Q.items() if a<=250000-e<b)}/{sum(a<=250000-e<b for e in Q)}" for a,b in ((0,12288),(12288,65536),(65536,131072),(131072,196608),(196608,250001))])
