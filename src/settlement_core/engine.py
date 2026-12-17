'F3G cash-delivery execution, with market matching derived from frozen F3F.'
from numba import njit
import numpy as np
from joint_planning.engine import SIGN
from joint_planning.engine import A
from joint_planning.engine import S1
from joint_planning.engine import ADMIT
from joint_planning.engine import E
from joint_planning.engine import FULL
from joint_planning.engine import RESERVED
from joint_planning.engine import TTL
from joint_planning.engine import U2
from joint_planning.engine import GROSS_LONG
from joint_planning.engine import U1
from joint_planning.engine import GROSS_SHORT
from joint_planning.engine import EQUITY
from joint_planning.engine import AVAILABLE
from joint_planning.engine import MARK_DRAWDOWN
from joint_planning.engine import MARGIN
from joint_planning.engine import OPENED
from joint_planning.engine import REASON
from joint_planning.engine import PARTIAL
from joint_planning.engine import LEAD
from joint_planning.engine import HELD
from joint_planning.engine import N1
from joint_planning.engine import FINISH
from physical_execution.execution import ENTER
from physical_execution.execution import CANCEL
from physical_execution.execution import SUBMIT
from joint_planning.engine import FIFO_DELAY
from joint_planning.engine import LOCK_DELAY
from joint_planning.engine import UNITS
from joint_planning.engine import WRONG_BARS


UNSEEN,ACCEPTED,BUSY,RISK_REJECT,CASH_REJECT=range(5)


ENTRY_SUBMIT, ENTRY_TTL, EXIT_SUBMIT, EXIT_RETRY, EXIT_SESSION, EXIT_FIFO = range(6)


OWNER,MINUTE,LEG,CODE,SIDE,SEQ,ENTRY_MINUTE,ENTRY,MARK,PRICE,VAR,LIFE,EX_FEE,BR_FEE,RELEASE = range(15)


O_OWNER,O_T,O_LEG,O_CODE,O_PENDING,O_ACTIVE_ENTRY,O_ACTIVE_EXIT,O_RESERVE = range(8)


@njit(cache=True)
def append(rows,n,values):
    if n==len(rows):
        expanded=np.empty((max(32,2*n),rows.shape[1]))
        expanded[:n]=rows
        rows=expanded
    rows[n]=values
    return rows,n+1
