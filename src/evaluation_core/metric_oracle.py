'Reporting-only oracle: continuous equity, period-local drawdown, parent cohorts.'
from math import isfinite
from statistics import mean


def completed_cohort(parents, first_day, last_day):
    """Rows: (unique parent, first absolute trading minute, last minute, lifetime net).
    Only normal market-completed parents may be passed. Inclusive day bounds.
    """
    seen = set()
    selected = []
    for key, first, last, net in parents:
        if key in seen or first < 0 or last < first or not isfinite(net):
            raise ValueError('invalid completed parent')
        seen.add(key)
        if first_day <= last//240 <= last_day:
            selected.append((first, last, net))
    wins = [n for _, _, n in selected if n > 0]
    losses = [-n for _, _, n in selected if n < 0]
    count = len(selected)
    w, l = mean(wins) if wins else None, mean(losses) if losses else None
    return dict(count=count, wins=len(wins), losses=len(losses), zero=count-len(wins)-len(losses),
                win_rate=len(wins)/count if count else None, avg_win=w, avg_loss=l,
                payoff=w/l if w is not None and l else None,
                holding_minutes=mean(b-a for a,b,_ in selected) if count else None,
                lifetime_completed_net=sum(n for _,_,n in selected),
                entered_before_period=sum(a//240 < first_day for a,_,_ in selected),
                overnight=sum(a//240 != b//240 for a,b,_ in selected))
