# join the rows of qsa-eval with the GPU samples: mean clock and last temperature of the prefill and the decode part
import sys,re,datetime
n=sys.argv[1]; S=[]
for l in open(f'.amp/in/logs/{n}.smi'):
    f=[x.strip() for x in l.split(',')]
    try: S.append((datetime.datetime.strptime(f[0],'%Y/%m/%d %H:%M:%S.%f').timestamp(),*map(float,f[1:6])))
    except (ValueError,IndexError): pass
print('peak GPU MiB',max(x[1] for x in S))
for l in open(f'.amp/in/logs/{n}.log'):
    m=re.search(r'  t ([\d.]+) ([\d.]+) ([\d.]+)$',l)
    if not m: print(l.rstrip()); continue
    a,b,c=map(float,m.groups()); o=[]
    for x,y in ((a,b),(b,c)):
        q=[s for s in S if x<=s[0]<=y] or [min(S,key=lambda s:abs(s[0]-x))]
        o.append(f'{sum(s[3] for s in q)/len(q):.0f} MHz {q[0][4]:.0f}-{max(s[4] for s in q):.0f} C {sum(s[5] for s in q)/len(q):.0f} W')
    print(l[:m.start()].rstrip(),'| prefill',o[0],'| decode',o[1])
