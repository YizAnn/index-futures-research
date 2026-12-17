'Event reference returns, integer hedge choices, and paired-day descriptions.'
import numpy as np


def integer_hedge(n1,n2,beta,base):
    """Smallest leg is base lots; round the larger leg to nearest risk nominal."""
    r=beta*n1/n2
    valid=np.isfinite(r)&np.isfinite(n1)&np.isfinite(n2)&(n1>0)&(n2>0)&(r>0)
    a=np.zeros_like(r,dtype=np.int64)
    b=a.copy()
    da=np.where(valid&(r<1),base/r,base)
    db=np.where(valid&(r>=1),base*r,base)
    valid&=np.isfinite(da)&np.isfinite(db)&(da<2**31)&(db<2**31)
    for d,x in ((da,a),(db,b)):
        x[valid]=np.maximum(base,np.floor(d[valid]+.5)).astype(int)
    return a,b,valid
