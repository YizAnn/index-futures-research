'Separate historical exchange schedules from the frozen teaching account fees.'
import numpy as np
from numba import njit
from continuous_execution.sessions import LAST_EVALUATION
import pandas as pd


MESSAGE_START=int(np.datetime64('2026-06-01','D').astype(int))


@njit(cache=True)
def settlement_message_fee(day,messages,filled_orders):
    """Calculate the marginal bands for one account, contract and session."""
    if day<MESSAGE_START or messages<=2000:
        return 0.
    high=messages>3*max(1,filled_orders)
    n2=max(0,min(messages,4000)-2000)
    n3=max(0,min(messages,8000)-4000)
    n4=max(0,messages-8000)
    return float(n2*(2 if high else 0)+n3*(6 if high else 4)+n4*(8 if high else 6))


def schedules(dates,*,high_frequency=None):
    d=pd.DatetimeIndex(dates)
    if (len(d)==0 or not d.is_unique or not d.is_monotonic_increasing or d.tz is not None or
            d[0]<pd.Timestamp('2020-01-02') or d[-1]>LAST_EVALUATION):
        raise ValueError('schedule outside registered dates')
    if d[-1]>=pd.Timestamp('2025-01-01') and type(high_frequency) is not bool:
        raise ValueError('state exchange high-frequency classification assumption')
    exchange=np.ones(len(d))
    old=(d>=pd.Timestamp('2021-08-16'))&(d<=pd.Timestamp('2023-12-31'))
    y24=(d>=pd.Timestamp('2024-01-08'))&(d<=pd.Timestamp('2024-12-31'))
    exchange[old|y24]=.5
    if high_frequency is False:
        exchange[d>=pd.Timestamp('2025-01-01')]=.5
    return np.where(d<pd.Timestamp('2023-03-20'),3.45,2.30),exchange
