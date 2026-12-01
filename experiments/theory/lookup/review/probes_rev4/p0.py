# exact / stored-number checks, no training
import json, math, random, statistics as st
W='/home/claude/topology-design/experiments/theory/worlds/'
def load(n): return json.load(open(W+n))['runs']
def boot(v, n=10000, seed=0):
    r=random.Random(seed); m=[]
    for _ in range(n):
        s=[v[r.randrange(len(v))] for _ in v]; m.append(st.median(s))
    m.sort(); return st.median(v), m[int(.05*n)], m[int(.95*n)]
for cov in (9,7):
    a=load(f'stage2_select_{cov}_tok_mono.json'); b=load(f'stage2_select_{cov}_tok_streams.json')
    for k in ('held','seen'):
        print(cov,k,'tok_mono/tok_streams', ['%.2f'%x for x in boot([x[k]/y[k] for x,y in zip(a,b)])])
    print(cov,'held-seen gap  tok_mono %.4f tok_streams %.4f'%(st.median([x['held']-x['seen'] for x in a]), st.median([x['held']-x['seen'] for x in b])))
    print(cov,'held/blend tok_mono %.3f tok_streams %.3f'%(st.median([x['held']/x['ref']['blend'] for x in a]), st.median([x['held']/x['ref']['blend'] for x in b])))
a=load('stage2_select_9_streams_self.json'); print('streams_self K=8 select held/blend per split', ['%.2f'%(x['held']/x['ref']['blend']) for x in a])
print(' share of splits with held <= 0.5 blend:', sum(x['held']<=0.5*x['ref']['blend'] for x in a),'/',len(a))
a=load('stage2_sum_9_streams_self.json'); print('streams_self K=8 sum held', ['%.3f'%x['held'] for x in a]); print(' refs', a[0]['ref'], json.load(open(W+'stage2_sum_9_streams_self.json'))['cfg'])
# sizes
d,K,w,mv,q=6,8,16,8,13
blocks=K*(w*d+d*w); bids=K*(q*d+q+q); keys=K*mv; enc=12*32+32+32*mv
print('bank: blocks',blocks,'bids',bids,'keys',keys,'encoder',enc,'total w/o enc',blocks+bids+keys,'with enc',blocks+bids+keys+enc)
ma_bank=K*(w*d+d*w)+K*(q*d+q)+2*K+2*K+K*d
print('bank multiply-adds per pass, all blocks:',ma_bank)
si_p=lambda W: W*W+23*W; si_c=lambda W: 2*(W*W+21*W)
sp_p=lambda W: W*W+22*W; sp_c=lambda W: W*W+20*W
for W_ in (25,26,39,40,74,75): print('static_item W',W_,'params',si_p(W_),'mult-adds/pass',si_c(W_),'| static_pooled params',sp_p(W_),'mult-adds',sp_c(W_))
for Kk in (6,8,12,24): print('K',Kk,'bank params w/o encoder',Kk*(2*w*d)+Kk*(q*d+2*q)+Kk*mv, 'hidden units',Kk*w,'(teacher 36)')
