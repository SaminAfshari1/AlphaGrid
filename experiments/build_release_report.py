from pathlib import Path
import json
import base64
import html
import shutil
import platform
import importlib.metadata

import pandas as pd

ROOT = Path("reports/crypto10_v200_frozen")
RESULTS = Path("reports/crypto10_v201_final_holdout")
OUT = Path("docs/v1_research")

OUT.mkdir(parents=True, exist_ok=False)

plan = json.loads(
    (ROOT / "final_holdout_plan.json").read_text()
)

protocol = json.loads(
    (ROOT / "research_protocol.json").read_text()
)

df = pd.read_csv(RESULTS / "summary.csv")

primary = df.loc[
    df.model == protocol["primary_candidate"]
].iloc[0]

columns = [
    "model",
    "return_pct",
    "monthly_pct",
    "drawdown_pct",
    "invested_pct",
    "final_value"
]

headers = [
    "Strategy",
    "Return (%)",
    "30-day equivalent (%)",
    "Drawdown (%)",
    "Exposure (%)",
    "Final value ($)"
]

table_rows = []

for _, row in df[columns].iterrows():

    table_rows.append([
        str(row.model),
        f"{row.return_pct:.2f}",
        f"{row.monthly_pct:.2f}",
        f"{row.drawdown_pct:.2f}",
        f"{row.invested_pct:.2f}",
        f"{row.final_value:.2f}"
    ])

markdown_table = (
    "| " + " | ".join(headers) + " |\n"
    + "| " + " | ".join(["---"] * len(headers)) + " |\n"
    + "\n".join(
        "| " + " | ".join(row) + " |"
        for row in table_rows
    )
)

shutil.copy2(
    RESULTS / "summary.csv",
    OUT / "holdout_summary.csv"
)

shutil.copy2(
    RESULTS / "final_holdout_equity.png",
    OUT / "holdout_equity.png"
)

shutil.copy2(
    "reports/crypto10_v191_risk_budget/summary.csv",
    OUT / "development_comparison.csv"
)

report = f"""# AlphaGrid — Final Research Evaluation

## Research objective

Investigate whether machine-learning portfolio allocation
and dynamic risk supervision can improve historical
risk-adjusted outcomes across multiple cryptocurrency assets.

## Methodology

- Hourly historical OHLCV data from Binance public archives.
- Ten cryptocurrency assets.
- Chronological training and validation.
- Frozen model and execution configuration.
- {plan["train_observations"]:,} training observations.
- {plan["validation_observations"]:,} validation observations.
- {plan["reserved_observations"]:,} reserved observations.
- Long-only portfolio with no leverage.
- One-bar delayed normal signal execution.
- Explicit transaction-cost assumptions.

## Final reserved evaluation

Period: {plan["holdout_start_utc"]} to
{plan["holdout_end_utc"]}.

Primary candidate: `{protocol["primary_candidate"]}`.

{markdown_table}

![Historical equity comparison](holdout_equity.png)

## Findings

The primary candidate returned {primary.return_pct:.2f}%
with a maximum drawdown of {primary.drawdown_pct:.2f}%.

Dynamic risk budgeting improved loss containment relative
to the unrestricted neural network. However, the primary
candidate lost money and underperformed the dynamically
risk-budgeted equal-weight benchmark.

## Limitations

- Historical simulation rather than actual trading.
- Fixed transaction-cost and execution assumptions.
- No guarantee of executable prices or liquidity.
- Potential asset-selection and survivorship bias.
- Repeated research on development periods.
- A single reserved evaluation period.
- No independently established persistent market alpha.

The reserved period must not be reused as an untouched
test after further strategy tuning.

## Conclusion

AlphaGrid demonstrates reproducible quantitative research
infrastructure and experimental risk management. It does
not establish a reliably profitable trading system.
"""

(OUT / "README.md").write_text(
    report,
    encoding="utf-8"
)

provenance = {
    "python": platform.python_version(),
    "packages": {},
    "assets": plan["assets"],
    "source_sha256": plan["source_sha256"],
    "frozen_model_sha256": plan["model_sha256"],
    "holdout_start_utc": plan["holdout_start_utc"],
    "holdout_end_utc": plan["holdout_end_utc"],
    "train_observations": plan["train_observations"],
    "validation_observations": plan["validation_observations"],
    "reserved_observations": plan["reserved_observations"],
    "fees": plan["fees"],
    "primary_candidate": protocol["primary_candidate"],
    "volatility_lookback": protocol["volatility_lookback"],
    "annualised_volatility_target":
        protocol["annualised_volatility_target"],
    "maximum_target_exposure":
        protocol["maximum_target_exposure"],
    "threshold":
        plan["threshold_selected_on_validation"],
    "rebalance_every":
        plan["rebalance_bars_selected_on_validation"]
}

for package in (
    "numpy",
    "pandas",
    "torch",
    "scikit-learn",
    "matplotlib",
    "pytest"
):

    provenance["packages"][package] = (
        importlib.metadata.version(package)
    )

(OUT / "provenance.json").write_text(
    json.dumps(provenance, indent=2)
)

chart = base64.b64encode(
    (OUT / "holdout_equity.png").read_bytes()
).decode("ascii")

cells = "".join(
    "<tr>" + "".join(
        f"<td>{html.escape(value)}</td>"
        for value in row
    ) + "</tr>"
    for row in table_rows
)

headings = "".join(
    f"<th>{html.escape(h)}</th>"
    for h in headers
)

dashboard = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>AlphaGrid Research Dashboard</title>
<style>
body {{
    background: #0b1220;
    color: #e5edf9;
    font-family: system-ui, sans-serif;
    margin: 0;
    line-height: 1.6;
}}
main {{
    max-width: 1200px;
    margin: auto;
    padding: 32px 20px;
}}
section {{
    background: #142034;
    border: 1px solid #25354e;
    border-radius: 14px;
    padding: 24px;
    margin: 24px 0;
    overflow-x: auto;
}}
h1 {{ font-size: 40px; margin-bottom: 4px; }}
.muted {{ color: #a4b3c9; }}
.metrics {{
    display: flex;
    flex-wrap: wrap;
    gap: 40px;
}}
.metric strong {{
    display: block;
    font-size: 28px;
}}
.loss {{ color: #fca5a5; }}
table {{
    border-collapse: collapse;
    width: 100%;
}}
th, td {{
    text-align: left;
    padding: 12px;
    border-bottom: 1px solid #304058;
}}
img {{ width: 100%; border-radius: 8px; }}
</style>
</head>
<body>
<main>
<h1>AlphaGrid</h1>
<p class="muted">
Multi-asset machine learning and portfolio risk research
</p>
<section>
<h2>Final reserved historical evaluation</h2>
<p>July–December 2025 | 4,320 hourly observations</p>
<div class="metrics">
<div class="metric">
    <span>Primary strategy return</span>
    <strong class="loss">{primary.return_pct:.2f}%</strong>
</div>
<div class="metric">
    <span>Maximum drawdown</span>
    <strong>{primary.drawdown_pct:.2f}%</strong>
</div>
<div class="metric">
    <span>Final hypothetical value</span>
    <strong>${primary.final_value:.2f}</strong>
</div>
</div>
</section>
<section>
<h2>Portfolio equity</h2>
<img src="data:image/png;base64,{chart}" alt="Historical equity curves">
</section>
<section>
<h2>Strategy comparison</h2>
<table>
<thead><tr>{headings}</tr></thead>
<tbody>{cells}</tbody>
</table>
</section>
<section>
<h2>Research conclusion</h2>
<p>
Dynamic risk budgeting reduced losses compared with
the unrestricted neural network, but the primary
candidate was unprofitable and underperformed the
dynamic equal-weight benchmark.
</p>
<p class="muted">
Historical simulation only. No live trading or
guaranteed investment performance.
</p>
</section>
</main>
</body>
</html>
"""

(OUT / "dashboard.html").write_text(
    dashboard,
    encoding="utf-8"
)

print("\n=== PUBLICATION ASSETS GENERATED ===")

for path in sorted(OUT.iterdir()):
    print(path)

print("\nNo raw market data was copied.")
print("Original frozen research remains unchanged.")
