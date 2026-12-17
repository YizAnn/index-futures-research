'Independent prefix checks on already-materialized records; no market I/O.'



def verify_members(rows, start, lower):
    """Training records: (stable_event_key, decision_day, maturity_day, label_valid)."""
    keys = set()
    for key, day, maturity, valid in rows:
        if key in keys or not valid or not lower <= day < start or not day <= maturity < start - 1:
            raise ValueError('duplicate, immature or out-of-window label')
        keys.add(key)
    return len(keys)
