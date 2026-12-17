'Independent F3F checks. Standard library only; no market I/O.'
from datetime import date
from math import isfinite
from statistics import mean
from math import sqrt
from statistics import stdev


def equity_metrics(dates, equity, calendar, capital, minute_equity=None):
    """Daily equity in exact frozen calendar order, including inactive days."""
    dates, calendar, equity = list(dates), list(calendar), list(equity)
    if dates != calendar or len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError('calendar mismatch')
    if len(equity) != len(dates) or len(dates) < 2 or not isfinite(capital) or capital <= 0:
        raise ValueError('invalid equity input')
    if any(date.fromisoformat(d).isoformat() != d for d in dates):
        raise ValueError('noncanonical date')
    if any(not isfinite(x) or x <= 0 for x in equity):
        raise ValueError('nonpositive or nonfinite equity')
    ret = [b/a-1 for a, b in zip([capital]+equity[:-1], equity)]
    def mdd(x):
        peak, worst = capital, 0.
        for v in x:
            if not isfinite(v) or v <= 0:
                raise ValueError('invalid marked equity')
            peak = max(peak, v)
            worst = max(worst, 1-v/peak)
        return worst
    vol = stdev(ret)*sqrt(252)
    annual = (equity[-1]/capital)**(252/len(ret))-1
    dd = mdd(equity)
    out = dict(net=equity[-1]-capital, total_return=equity[-1]/capital-1,
               annual_return=annual, annual_volatility=vol,
               sharpe=mean(ret)*252/vol if vol else None,
               daily_mdd=dd, calmar=annual/dd if dd else None)
    if minute_equity is not None:
        x = list(minute_equity)
        if len(x) != 240*len(dates) or any(abs(a-b)>1e-6 for a,b in zip(x[239::240],equity)):
            raise ValueError('minute/day bridge mismatch')
        out['minute_mdd'] = mdd(x)
        out['calmar_minute'] = annual/out['minute_mdd'] if out['minute_mdd'] else None
    return out


def fee(fill_open, trade_side, multiplier, close_today=False,
        today_bp=3.45, slip_ticks=1, tick=.2, broker=2.):
    """Per-hand B accounting: reference open plus adverse price; slip separate."""
    if trade_side not in (-1, 1) or min(fill_open,multiplier,tick) <= 0 or min(today_bp,slip_ticks,broker) < 0:
        raise ValueError('invalid fee input')
    execution = fill_open+trade_side*tick*slip_ticks
    if execution <= 0:
        raise ValueError('invalid execution price')
    return (execution*multiplier*(today_bp if close_today else .23)/1e4,
            tick*slip_ticks*multiplier, broker)
