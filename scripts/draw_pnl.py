"""Make the 2024 P&L bridge from a published aggregate CSV (stdlib only)."""
import csv
from decimal import Decimal as D
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / "data/pnl-2024.csv").open(newline="", encoding="utf-8") as file:
    amounts = {row["component"]: D(row["cny_10k"]) for row in csv.DictReader(file)}
assert amounts["intraday_gross"] + amounts["overnight_gross"] == amounts["gross"]
assert amounts["gross"] + amounts["trading_cost"] == amounts["net"]
bars = [
    (0, amounts["intraday_gross"], "Intraday", "intraday_gross"),
    (amounts["intraday_gross"], amounts["gross"], "Overnight", "overnight_gross"),
    (0, amounts["gross"], "Gross", "gross"),
    (amounts["gross"], amounts["net"], "Trading costs", "trading_cost"),
    (0, amounts["net"], "Net", "net"),
]

def y(value):
    return 137 - float(value) * 4.8

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 380" role="img" aria-labelledby="title summary">',
       '<title id="title">Why the primary account lost money in 2024</title>',
       '<desc id="summary">Intraday −29.74, overnight +32.98, gross +3.24, trading costs −13.98, net −10.74. Amounts in 10,000 CNY.</desc>',
       '<rect width="780" height="380" rx="12" fill="#f7f4ee"/>',
       '<g font-family="Helvetica, Arial, sans-serif" fill="#25383a">',
       '<text x="35" y="40" font-size="23" font-weight="bold">A small gross gain became a net loss in 2024</text>',
       '<text x="35" y="66" font-size="14">Primary simulated account · 10,000 CNY</text>']
for tick in (5, 0, -10, -20, -30):
    svg.append(f'<line x1="81" y1="{y(tick):.1f}" x2="744" y2="{y(tick):.1f}" stroke="{ "#687b7c" if tick == 0 else "#dedbd2" }"/>')
    svg.append(f'<text x="69" y="{y(tick)+4:.1f}" font-size="12" text-anchor="end">{tick}</text>')
for i, (start, end, label, k) in enumerate(bars):
    x = 127 + 136 * i
    a, b = sorted((y(start), y(end)))
    color = "#287b68" if amounts[k] > 0 else "#b15345"
    svg.append(f'<rect x="{x-34}" y="{a:.1f}" width="68" height="{b-a:.1f}" rx="3" fill="{color}"/>')
    anchor_y = (a - 7) if amounts[k] > 0 else (b + 17)
    svg.append(f'<text x="{x}" y="{anchor_y:.1f}" font-size="13" font-weight="bold" text-anchor="middle">{amounts[k]:+.2f}</text>')
    svg.append(f'<text x="{x}" y="329" font-size="13" text-anchor="middle">{label}</text>')
    if i < len(bars) - 1:
        svg.append(f'<line x1="{x+34}" y1="{y(end):.1f}" x2="{x+102}" y2="{y(end):.1f}" stroke="#687b7c" stroke-dasharray="4 4"/>')
svg += ['<text x="35" y="358" font-size="12">Attribution of the observed replay path, not a counterfactual without a trading leg.</text>',
        '</g></svg>']
(root / "figures/pnl-2024.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
