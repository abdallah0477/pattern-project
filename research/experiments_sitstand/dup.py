import numpy as np, warnings
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'sitstand.py')).read().split("meths=")[0])
from sklearn.neighbors import NearestNeighbors
REST=np.setdiff1d(np.arange(561),BLK)
from sklearn.preprocessing import StandardScaler as S; s=S().fit(np.vstack([XA[:,REST],XB[:,REST]])); A=s.transform(XA[:,REST]); B=s.transform(XB[:,REST])
nn=NearestNeighbors(n_neighbors=2).fit(A)
dAB,iAB=nn.kneighbors(B,1); dAA,_=nn.kneighbors(A,2)
print("B->A NN dist median",np.median(dAB),"min",dAB.min(),"frac<1e-6",(dAB<1e-6).mean())
print("A->A NN dist (excl self) median",np.median(dAA[:,1]),"min",dAA[:,1].min())
print("label agreement of B with its NN in A:",(yA[iAB[:,0]]==yB).mean())
