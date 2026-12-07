import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.multiclass import OutputCodeClassifier, OneVsOneClassifier
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","data","Student_Release_v2")+"/"
def load(p):
    df=pd.read_csv(R+p); return df[[str(i) for i in range(561)]].to_numpy(float), df.target.to_numpy(int)
XA,yA=load("Device_A/train_data.csv")
XB,yB=load("Device_B/train_data.csv")
BLK=np.arange(15,136)
def center(X):
    Z=X.copy(); Z[:,BLK]=X[:,BLK]-np.median(X[:,BLK],axis=1,keepdims=True); return Z
lr=lambda C=1.0: make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000))
STAT=np.array([3,4,5]); SS=np.array([3,4])
def flat(Xs,ys,Xt): return lr().fit(Xs,ys).predict(Xt)
def hier(Xs,ys,Xt,spec):
    gate=lr().fit(Xs,np.isin(ys,STAT)); g=gate.predict(Xt)
    d=np.isin(ys,STAT)
    md=lr().fit(Xs[~d],ys[~d]); ms=spec().fit(Xs[d],ys[d])
    p=np.empty(len(Xt),int)
    if (~g).any(): p[~g]=md.predict(Xt[~g])
    if g.any(): p[g]=ms.predict(Xt[g])
    return p
def pair(Xs,ys,Xt,spec):
    base=lr().fit(Xs,ys); p=base.predict(Xt)
    m=np.isin(ys,SS); sp=spec().fit(Xs[m],ys[m])
    k=np.isin(p,SS)
    if k.any(): p[k]=sp.predict(Xt[k])
    return p
def ecoc(Xs,ys,Xt): return make_pipeline(StandardScaler(),OutputCodeClassifier(LogisticRegression(max_iter=3000),code_size=3,random_state=0)).fit(Xs,ys).predict(Xt)
def ovo(Xs,ys,Xt): return make_pipeline(StandardScaler(),OneVsOneClassifier(LogisticRegression(max_iter=3000))).fit(Xs,ys).predict(Xt)
def svm(Xs,ys,Xt): return make_pipeline(StandardScaler(),SVC(C=10,gamma="scale")).fit(Xs,ys).predict(Xt)
rbf=lambda: make_pipeline(StandardScaler(),SVC(C=10,gamma="scale"))
meths={"flat LR":flat,
 "hier LR/LR":lambda a,b,c:hier(a,b,c,lr),
 "hier LR/RBF-SVM":lambda a,b,c:hier(a,b,c,rbf),
 "pair LR + LR sit/stand":lambda a,b,c:pair(a,b,c,lr),
 "pair LR + RBF sit/stand":lambda a,b,c:pair(a,b,c,rbf),
 "OvO LR":ovo,"ECOC LR (code 3)":ecoc,"flat RBF-SVM":svm}
for name,f in meths.items():
    out=[]
    for Xs,ys,Xt,yt in [(XA,yA,XB,yB),(XB,yB,XA,yA)]:
        p=f(center(Xs),ys,center(Xt)); cm=confusion_matrix(yt,p,labels=range(6))
        out.append(f"acc={accuracy_score(yt,p)*100:.2f} sit->stand={cm[3,4]} stand->sit={cm[4,3]} dyn-confus={cm[:3,:3].sum()-np.trace(cm[:3,:3])}")
    print(f"{name:26s} A->B {out[0]} | B->A {out[1]}",flush=True)
