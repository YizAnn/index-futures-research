'Shared chronological basket account with owner lots and exchange offset audit.'
from numba import njit
import numpy as np
from physical_execution.execution import legal
from physical_execution.execution import qidx


E,DUE,A,B,S1,S2,SIGN,U1,U2,UNITS,LEAD,PAIR,TTL,N1,N2,ALL_OR_NONE,BETA = range(17)


ADMIT,FINISH,MATCHED,REASON,WRONG_BARS,WRONG_NIGHT,WRONG_LOTS,WRONG_VALUE,OPENED,CLOSED,DELAY,LOCK_DELAY,FIFO_DELAY = range(13)


WAIT,ACTIVE,FULL,PARTIAL,ROLLBACK,NO_FILL,CASH,OVERLAP,RESIDUAL = range(9)


EQUITY,MARGIN,RESERVED,AVAILABLE,GROSS_LONG,GROSS_SHORT,WRONG,HELD,MARK_DRAWDOWN,NET_NOMINAL,NET_BETA,GROSS_BETA = range(12)


@njit(cache=True)
def quote_index(quotes, starts, offsets, expiry, days, c, t):
    if c < 0 or days[t//240]>expiry[c]:
        return -1
    j=qidx(starts,offsets,c,t)
    return j if j>=0 and legal(quotes[j]) else -1


@njit(cache=True)
def action_log(journal, ptr, i,t,k,action,n,px,fee,broker,slip,gross,opened):
    if ptr==len(journal):
        new = np.empty((2*len(journal),11))
        new[:ptr]=journal
        journal=new
    journal[ptr,0]=i
    journal[ptr,1]=t
    journal[ptr,2]=k
    journal[ptr,3]=action
    journal[ptr,4]=n
    journal[ptr,5]=px
    journal[ptr,6]=fee
    journal[ptr,7]=broker
    journal[ptr,8]=slip
    journal[ptr,9]=gross
    journal[ptr,10]=opened
    return journal,ptr+1


@njit(cache=True)
def paired(p,u):
    if u[0]==0:
        return p[1]//u[1]
    if u[1]==0:
        return p[0]//u[0]
    return min(p[0]//u[0],p[1]//u[1])


@njit(cache=True)
def refresh_mark(i,k,px,sign,mult,s,pos,mark,ledger,day):
    gain=0.
    if px>0:
        if mark[i,k]>0:
            gain=(px-mark[i,k])*pos[i,k]*sign*mult
            ledger[day,s,0]+=gain
        mark[i,k]=px
    return gain


@njit(cache=True)
def fifo_limit(active,n,code,sgn,offset,first,i,k,t,plans,opened,closed,times,locks):
    """Cut at the global FIFO head of the same side and executable offset."""
    limit=1<<62
    for q in range(n):
        j=active[q]
        for l in range(2):
            if i==j and k==l:
                continue
            if int(plans[j,A+l])!=code or opened[j,l]==closed[j,l]:
                continue
            side=int(plans[j,SIGN])*(1 if l==0 else -1)
            if side!=sgn:
                continue
            j0=closed[j,l]
            # Both offsets are representable independently. Lots within an offset use global FIFO.
            if offset and times[j,l,j0]//240<t//240:
                while j0<opened[j,l] and times[j,l,j0]//240<t//240:
                    j0+=1
            if j0<opened[j,l]:
                candidate=times[j,l,j0]
                if (candidate//240==t//240)==offset:
                    priority=candidate*locks+2*j+l
                    if priority<limit:
                        limit=priority
    return limit
