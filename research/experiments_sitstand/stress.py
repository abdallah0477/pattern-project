import numpy as np, warnings
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'sitstand.py')).read().split("meths=")[0])
REST=np.setdiff1d(np.arange(561),BLK)
def shift(X,sd,k,rng):
    Z=X.copy()
    for _ in range(2):
        L=rng.integers(20,61); s=rng.integers(0,len(REST)-L); cols=REST[s:s+L]
        Z[:,cols]+=rng.choice([-1,1])*k*sd[cols]
    return Z
mods={"LR C=1":lambda:lr(1.0),"RBF C=10":lambda:make_pipeline(StandardScaler(),SVC(C=10,gamma='scale'))}
for name,mk in mods.items():
    for k in [0,1,3]:
        accs=[]
        for Xs,ys,Xt,yt in [(XA,yA,XB,yB),(XB,yB,XA,yA)]:
            m=mk().fit(center(Xs),ys); sd=Xs.std(0)
            for seed in range(5 if k else 1):
                rng=np.random.default_rng(100+seed)
                accs.append(accuracy_score(yt,m.predict(center(shift(Xt,sd,k,rng)))))
        print(f"{name} k={k}: mean={100*np.mean(accs):.2f} worst={100*np.min(accs):.2f}",flush=True)
print("--- with offset augmentation (3 copies, 1-3 random blocks anywhere, +-U(0,4) std) ---",flush=True)
def aug(X,y,sd,rng):
    Xs=[X]; ys=[y]
    for c in range(3):
        Z=X.copy()
        for i in range(len(Z)):
            for _ in range(rng.integers(1,4)):
                L=rng.integers(10,81); s=rng.integers(0,561-L)
                Z[i,s:s+L]+=rng.uniform(-4,4)*sd[s:s+L]
        Xs.append(Z); ys.append(y)
    return np.vstack(Xs),np.concatenate(ys)
for name,mk in mods.items():
    res={}
    for Xs,ys,Xt,yt in [(XA,yA,XB,yB),(XB,yB,XA,yA)]:
        sd=Xs.std(0); Xa,ya=aug(Xs,ys,sd,np.random.default_rng(7))
        m=mk().fit(center(Xa),ya)
        for k in [0,1,3]:
            for seed in range(5 if k else 1):
                rng=np.random.default_rng(100+seed)
                res.setdefault(k,[]).append(accuracy_score(yt,m.predict(center(shift(Xt,sd,k,rng)))))
    for k,a in res.items(): print(f"{name}+aug k={k}: mean={100*np.mean(a):.2f} worst={100*np.min(a):.2f}",flush=True)
