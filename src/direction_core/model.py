'Quarterly, embargoed predictors with explicitly normalized regularization.'
from direction_core.config import NAMES
import numpy as np
import pandas as pd


def transform(a,b,clip=True):
    if clip:
        lo,hi=np.quantile(a,[.01,.99],axis=0)
        a,b=a.clip(lo,hi),b.clip(lo,hi)
    mu=a.mean(0)
    sd=a.std(0)
    sd[sd==0]=1
    return (a-mu)/sd,(b-mu)/sd


def ridge(a,y,b,lam):
    mean=a.mean(0)
    xx=a-mean
    rhs=(xx.T@(y-y.mean()))/len(a)
    beta=np.linalg.solve((xx.T@xx)/len(a)+lam*np.eye(a.shape[1]),rhs)
    return (b-mean)@beta+y.mean()


def interaction(x,arm):
    g,d,s,m,p,v,u,pv,pu,volume=x.T
    values=(g*abs(s),s*abs(g),d*abs(m),m*abs(d)) if arm=='R1' else (p*pv,p*pu,s*pv,s*pu)
    return np.column_stack(values)


def design(f,train,take,arm):
    a,b=transform(f.loc[train,list(NAMES)].to_numpy(),f.loc[take,list(NAMES)].to_numpy())
    if arm in ('R1','R2'):
        i,j=transform(interaction(a,arm),interaction(b,arm),clip=False)
        a,b=np.column_stack((a,i)),np.column_stack((b,j))
    categories=np.column_stack((np.eye(4)[f.s],np.eye(7)[f.clock]))
    ca,cb=categories[train],categories[take].copy()
    cb[:,ca.sum(0)==0]=0
    return np.column_stack((a,ca)),np.column_stack((b,cb))


def training(f,dates,start,months):
    when=dates[start]
    lo=0 if months=='expanding' else dates.searchsorted(when.to_period('Q').start_time-pd.DateOffset(months=months))
    # Maturity day strictly before the full embargo session.
    take=(f.day>=lo)&(f.day<start)&(f.maturity<start-1)&f.available&np.isfinite(f.y)
    return take.to_numpy(),lo
