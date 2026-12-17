"""A fictional two-leg trade: this is not a futures pricing or execution engine."""
from dataclasses import dataclass
from decimal import Decimal as D


@dataclass(frozen=True)
class Leg:
    signed_contracts: int  # positive = long, negative = short
    entry: D
    exit: D
    multiplier: D
    round_trip_fee_per_contract: D
    slippage_per_side_points: D

    def account(self):
        count = abs(self.signed_contracts)
        gross = self.signed_contracts * (self.exit - self.entry) * self.multiplier
        costs = count * (self.round_trip_fee_per_contract
                         + 2 * self.slippage_per_side_points * self.multiplier)
        return gross, costs, gross - costs


def main():
    # Invented prices and costs; no claim about exchange rules or fee schedules.
    legs = [Leg(2, D("100"), D("101"), D("10"), D("5"), D("0.3")),
            Leg(-1, D("200"), D("199"), D("10"), D("5"), D("0.3"))]
    accounts = [leg.account() for leg in legs]
    assert accounts == [(D("20"), D("22"), D("-2")), (D("10"), D("11"), D("-1"))]
    gross, costs, net = (sum(values) for values in zip(*accounts))
    assert (gross, costs, net) == (D("30"), D("33"), D("-3"))
    print(f"Synthetic two-leg trade: gross={gross:.2f}, costs={costs:.2f}, net={net:.2f}")


if __name__ == "__main__":
    main()
