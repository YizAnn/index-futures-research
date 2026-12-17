'Reporting checks for post-close exchange charges; independent of trading code.'
from math import isfinite
from datetime import date


def gradient(day, messages, filled):
    if type(messages) is not int or type(filled) is not int or not 0 <= filled <= messages:
        raise ValueError('invalid order counts')
    if date.fromisoformat(day) < date(2026, 6, 1):
        return 0
    high = messages > 3 * max(1, filled)
    return (max(0,min(messages,4000)-2000)*(2 if high else 0)
            + max(0,min(messages,8000)-4000)*(6 if high else 4)
            + max(0,messages-8000)*(8 if high else 6))


def allocate_fee(fee, owner_counts):
    """Reporting-only pro rata allocation within one physical contract/day.
    Original message identity counts, not lots or fills; exact fee sum to rounding.
    """
    if not isfinite(fee) or fee < 0 or any(type(v) is not int or v < 0 for v in owner_counts.values()):
        raise ValueError('invalid fee or message counts')
    total = sum(owner_counts.values())
    if not total and fee:
        raise ValueError('fee without messages')
    return {k:fee*v/total if total else 0. for k,v in owner_counts.items()}


def reconcile_day(previous, closing, gross, exchange, broker, slip, teaching, gradient_fee, product_net, mechanism_net, tolerance=5e-5):
    """exchange/broker already include delivery costs; do not subtract them twice."""
    expected = gross-exchange-broker-slip-teaching-gradient_fee
    errors = {'equity':closing-previous-expected,'products':sum(product_net)-expected,'mechanisms':sum(mechanism_net)-expected}
    if any(not isfinite(v) or abs(v)>tolerance for v in errors.values()):
        raise ValueError(f'daily ledger mismatch: {errors}')
    return errors
