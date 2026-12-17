'Local sequential basket replay and independent integer-volume upper bounds.'
from numba import njit
import numpy as np


SUBMIT,CANCEL,ENTER,TRIM,EXIT=range(5)


@njit(cache=True)
def qidx(starts,offsets,c,t):
    j=offsets[c]+t-starts[c]
    return j if offsets[c]<=j<offsets[c+1] else -1


@njit(cache=True)
def legal(q):
    return (np.isfinite(q[:5]).all() and np.min(q[:4])>0 and q[1]>=max(q[0],q[3])
            and q[2]<=min(q[0],q[3]) and q[4]>0)
