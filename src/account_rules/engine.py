'Independent F3F execution policies derived from the pinned F3D kernel.'
from joint_planning.engine import DUE
from numba import njit
from joint_planning.engine import A
from joint_planning.engine import SIGN
import numpy as np
from joint_planning.engine import N1
from joint_planning.engine import S1
from joint_planning.engine import U1


@njit(cache=True)
def projected_risk(active,n,i,trial,fill_leg,plan,mech,pos,opened,limits,mark,mult,sigma,corr,
                   equity,target,risk_mode):
    """Upper bound over the complete rectangle of possible signed fills per symbol."""
    if target<=0.:
        return True
    center=np.zeros(4)
    low=np.zeros(4)
    high=np.zeros(4)
    unsigned=np.zeros(4)
    for index in range(n+1):
        j=active[index] if index<n else i
        if j==i and index<n:
            continue
        if j<0:
            continue
        if risk_mode!=2 and mech[j]!=0:
            continue
        for k in range(2):
            if j==i and fill_leg<0:
                pending=trial*int(plan[i,U1+k])
            elif j==i and fill_leg==k:
                pending=trial
            else:
                pending=limits[j,k]-opened[j,k]
                if pending<0:
                    pending=0
            if not (pos[j,k] or pending):
                continue
            s=int(plan[j,S1+k])
            if not np.isfinite(sigma[s]) or sigma[s]<=0.:
                return False
            px=mark[j,k]*mult[s]
            if not np.isfinite(px) or px<=0.:
                px=plan[j,N1+k]
            if not np.isfinite(px) or px<=0.:
                return False
            sg=plan[j,SIGN]*(1. if k==0 else -1.)
            b=px*sigma[s]
            center[s]+=pos[j,k]*sg*b
            unsigned[s]+=(pos[j,k]+pending)*b
            if sg>0:
                high[s]+=pending*b
            else:
                low[s]-=pending*b
    for s in range(4):
        if unsigned[s] > target*equity/2.:
            return False
    axes=np.empty(4,np.int64)
    n_dim=0
    for s in range(4):
        if high[s]!=0. or low[s]!=0.:
            axes[n_dim]=s
            n_dim+=1
    v=np.empty(4)
    for mask in range(1<<n_dim):
        v[:]=center
        for j in range(n_dim):
            s=axes[j]
            v[s]+=high[s] if mask&(1<<j) else low[s]
        var=0.
        for j in range(4):
            for k in range(4):
                if v[j] and v[k]:
                    if not np.isfinite(corr[j,k]):
                        return False
                    var+=v[j]*v[k]*corr[j,k]
        if var > (target*equity)**2:
            return False
    return True


@njit(cache=True)
def finance_room(balance,used,reserved,used_m,reserve_m,sleeve,budget,share,w):
    free=min(balance-used-reserved,budget*balance-used-reserved)
    if not share:
        limit=(w if sleeve==0 else 1.-w)*budget*balance
        free=min(free,limit-used_m[sleeve]-reserve_m[sleeve])
    return max(0.,free)


@njit(cache=True)
def append_active(active,n,i,plans):
    k=n
    while k>0 and plans[active[k-1],DUE]>plans[i,DUE]:
        active[k]=active[k-1]
        k-=1
    active[k]=i


@njit(cache=True)
def fill_order(active,n,mech,mode):
    if mode==0:
        return active[:n]
    result=np.empty(n,np.int64)
    ix=0
    for m in (mode-1,2-mode):
        for k in range(n):
            j=active[k]
            if mech[j]==m:
                result[ix]=j
                ix+=1
    return result


@njit(cache=True)
def at_head(active,n,owner,leg,code,sign,plan,opened,closed,sequence):
    current=sequence[owner,leg,closed[owner,leg]]
    for rank in range(n):
        i=active[rank]
        for k in range(2):
            if int(plan[i,A+k])!=code or opened[i,k]<=closed[i,k]:
                continue
            side=plan[i,SIGN]*(1 if k==0 else -1)
            if sign==side and sequence[i,k,closed[i,k]]<current:
                return False
    return True
