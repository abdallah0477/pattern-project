import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","data","Student_Release_v2")+"/"
def load(p):
    df=pd.read_csv(R+p); return df[[str(i) for i in range(561)]].to_numpy(float), df.target.to_numpy(int)
XA,yA=load("Device_A/train_data.csv")
XB,yB=load("Device_B/train_data.csv")
BLK=np.arange(15,136); NOI=np.arange(65,266)
print("per-class mean of row std over 136-265, A:",[round(XA[yA==k][:,136:266].std(1).mean(),3) for k in range(6)])
print("B:",[round(XB[yB==k][:,136:266].std(1).mean(),3) for k in range(6)])
def cen(X):
    Z=X.copy(); Z[:,BLK]-=np.median(X[:,BLK],1,keepdims=True); return Z
def std_(X):
    Z=X.copy(); m=np.median(X[:,BLK],1,keepdims=True); s=X[:,BLK].std(1,keepdims=True); Z[:,BLK]=(X[:,BLK]-m)/s; return Z
def cen_clean(X):  # center only 15-64 using its own median, drop 65-265
    Z=X.copy(); b=np.arange(15,65); Z[:,b]-=np.median(X[:,b],1,keepdims=True); keep=np.setdiff1d(np.arange(561),NOI); return Z[:,keep]
LR=lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000))
RBF=lambda: make_pipeline(StandardScaler(),SVC(C=10,gamma="scale"))
for nm,f in [("center",cen),("median/std",std_),("center15-64 + drop65-265",cen_clean)]:
    for mn,mk in [("LR",LR),("RBF",RBF)]:
        r=[]
        for Xs,ys,Xt,yt in [(XA,yA,XB,yB),(XB,yB,XA,yA)]:
            p=mk().fit(f(Xs),ys).predict(f(Xt)); r.append(f"{100*(p==yt).mean():.2f} ss={((yt==3)&(p==4)).sum()+((yt==4)&(p==3)).sum()}")
        print(f"{nm:28s} {mn}: A->B {r[0]} | B->A {r[1]}",flush=True)
