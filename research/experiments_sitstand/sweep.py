import numpy as np, time, warnings, sys
warnings.filterwarnings("ignore")
sys.argv=['x']; exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'sitstand.py')).read().split("meths=")[0])
from sklearn.metrics import confusion_matrix
def run(name,mk,cen=True):
    r=[]
    for Xs,ys,Xt,yt in [(XA,yA,XB,yB),(XB,yB,XA,yA)]:
        f=center if cen else (lambda X:X)
        m=mk().fit(f(Xs),ys); p=m.predict(f(Xt)); cm=confusion_matrix(yt,p,labels=range(6))
        r.append(f"{accuracy_score(yt,p)*100:.2f} (ss={cm[3,4]+cm[4,3]})")
    extra=""
    if hasattr(m[-1],"n_support_"):
        x=f(Xt[:1]); t=time.perf_counter()
        for i in range(200): m.predict(f(Xt[i:i+1]))
        extra=f" nSV={m[-1].n_support_.sum()} single-row predict={1e3*(time.perf_counter()-t)/200:.2f} ms"
    print(f"{name:28s} A->B {r[0]}  B->A {r[1]}{extra}",flush=True)
for C in [0.1,1,10,100]: run(f"LR C={C}",lambda C=C:lr(C))
for C in [1,10,100]: run(f"RBF C={C}",lambda C=C:make_pipeline(StandardScaler(),SVC(C=C,gamma='scale')))
run("RBF C=10 NO centering",lambda:make_pipeline(StandardScaler(),SVC(C=10,gamma='scale')),cen=False)
run("poly2 SVC C=10",lambda:make_pipeline(StandardScaler(),SVC(kernel='poly',degree=2,C=10)))
