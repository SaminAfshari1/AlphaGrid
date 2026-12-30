# Future research: AlphaGrid v2

## Purpose

The original vision was a population of learning policies which could learn individually, evolve collectively and adapt to different market conditions. The current framework provides a much more useful foundation for this idea than a simulator that rewards apparently profitable behaviour without accounting for risk. The next objective is to investigate whether combining gradient-based learning, evolution and richer portfolio decisions produces a demonstrable advantage after realistic costs.

The negative v1 holdout is the starting point for this work. It must remain unchanged. Future releases may use those dates for development but cannot call them an unseen evaluation again. A doubling of capital in a few months is not a sensible acceptance criterion: it would require extraordinary sustained returns and could encourage the optimiser to exploit excessive risk or the simulator itself.

## Phase 1 — A more reliable research environment (v2.0)

**Estimated effort: 1–2 weeks.**

- Preserve v1 as the reference branch and tag. Create a separate v2 development branch.
- Define immutable data manifests, configuration files, experiment identifiers, git revisions, random seeds and reproducible run metadata.
- Add point-in-time universe selection based on information available on each date, sufficient trading history and liquidity. Include delisted markets where data permits. Do not pick assets by their later performance.
- Separate development, inner validation, outer evaluation and a new final holdout. Purge labels that cross partition boundaries; apply suitable embargoes for overlapping longer targets.
- Implement risk-matched passive portfolios and a residualised forecast evaluation. Compare against cash, equal weight and simple trend/volatility strategies.

Success means a clean test suite, reproducible chronological splits, no overlap with a newly defined reserved test, and a baseline report. The same main cost assumptions and market sets should be shared by all experimental algorithms.

## Phase 2 — Signed positions and a derivatives simulator (v2.1)

**Estimated effort: 2–3 weeks.**

A spot portfolio uses non-negative weights. A long/short portfolio requires signed notional positions: positive for long, negative for short. Net exposure is the sum of signed positions; gross exposure is the sum of their absolute values. A market-neutral portfolio can have zero net exposure but substantial gross risk.

Do not extend the present weight engine by merely permitting negative numbers or multiplying returns by leverage. Build a separate derivatives ledger with an explicit contract specification.

Proposed modules:

```text
src/alphagrid/derivatives/
    contracts.py       contract size, precision, mark/index conventions
    ledger.py          collateral, realised/unrealised PnL, fees, funding
    margin.py          initial and maintenance margin requirements
    liquidation.py     liquidation events, penalties and gap handling
    simulator.py       chronological fills and account transitions
    risk.py            independent gross/net, collateral and exposure limits
```

Start with one linear perpetual contract played back using suitable public historical derivatives data. Implement isolated margin: collateral is allocated to each position independently. For a linear contract, the unrealised PnL is signed quantity times contract size times the change in mark price. Equity attributable to a position is its collateral plus realised/unrealised PnL net of relevant costs, with the same accounting conventions used throughout.

Funding payments, maker/taker fees, entry and exit costs, margin requirements, mark prices and maintenance tiers need explicit timestamps and contract-specific rules. Do not infer liquidation merely from a closing-price return; an intrabar mark-price move can cross the maintenance boundary and reverse before the candle closes. If only OHLC data is available, document ambiguous intrabar ordering and use conservative scenario tests. Handle gaps beyond the liquidation boundary rather than inventing an exact fill.

Keep leverage disabled in the first implementation. Establish that a 1x long-equivalent case matches a comparable unleveraged account net of contract-specific costs. Then introduce bounded synthetic leverage and signed positions in simulation only. The risk engine, rather than the evolving policy, owns hard limits.

Verification: deterministic long/short examples, cash conservation, position closure, funding sign and timing, margin tiers, liquidation boundary and gap cases, no allocation at unavailable prices, and prefix-independence under changes to future returns. No actual margin borrowing or exchange orders are needed.

## Phase 3 — Gradient learning and direct decision objectives (v2.2)

**Estimated effort: 1–2 weeks.**

Retain the v1 supervised MLP as the reference model. Investigate longer-horizon return distributions, relative return ranking and uncertainty-aware forecasts. In addition to predicting expected returns, estimate the confidence or distribution of outcomes. An uncertain prediction should not automatically receive a large position.

A neural policy may directly output signed portfolio proposals. Use a bounded differentiable mapping or a differentiable portfolio proxy to keep proposals within exposure constraints. Hard execution rules and liquidation are not differentiable in general; train using a clearly identified surrogate and rank policies with the precise event simulator. Do not pretend that a gradient through an approximate simulator includes actual liquidation risk.

Sequence models and attention are candidates, not a requirement. Begin with a small MLP and match compute, samples and seeds for comparisons. This helps distinguish the value of learning objectives from the value of additional model complexity.

Success requires correctly aligned targets, train-only transformations, valid outputs, seed stability and improved validation loss or allocation metrics before adding evolutionary complexity.

## Phase 4 — Lamarckian evolution (v2.3)

**Estimated effort: 2–3 weeks.**

In ordinary evolutionary optimisation, individuals are selected according to fitness and their inherited parameters are modified. In a Lamarckian approach, improvements acquired through each individual's gradient training are copied back into the inheritable parameter representation. An offspring can therefore start from a trained parent's parameters rather than learning everything from scratch.

An individual can contain:

- A compatible PyTorch architecture identifier and trained parameter tensors.
- Learnable hyperparameters such as learning rate, weight decay and forecasting horizon.
- Allocation parameters such as confidence thresholds and risk aversion, constrained by the common external risk policy.
- Lineage ID, parent ID, generation, seed and training/evaluation history.

Begin with fixed topology and mutate compatible tensors or hyperparameters. Only add crossover between parameter representations with compatible shapes and semantics; arbitrary mixing of differently sized layers is not meaningful. Architecture evolution can come later, with explicit weight inheritance or reinitialisation for changed layers.

```mermaid
flowchart TD
    A[Initial population] --> B[Local gradient training on training window]
    B --> C[Persist learned weights into genome]
    C --> D[Evaluate exact simulator on inner validation]
    D --> E[Select diverse high-fitness individuals]
    E --> F[Copy inherited weights and mutate offspring]
    F --> B
    E --> G[Freeze candidate before outer test]
```

A representative generational loop is: train each individual for a fixed gradient budget, evaluate with the same execution assumptions, record its improved weights, select parents, generate offspring and repeat. Validation used within evolution is development data. Outer test returns must not influence subsequent mutations or population choices.

Fitness should not be raw profit alone. Compare net growth, drawdown, tail loss, turnover, liquidation frequency and performance across market regimes. Reject infeasible accounts before ranking, and consider Pareto selection rather than collapsing all objectives into an arbitrary scalar. Bound every mutation; evolved parameters cannot override liquidation rules or remove risk limits.

Use ablations with identical total computational budgets: supervised gradient-only, evolution-only, Baldwinian learning (local learning affects fitness but acquired parameters are not inherited), Lamarckian learning and random search. Compare multiple seeds and report the spread, not just the best run.

Acceptance: tests establish that offspring really inherit post-training weights; deterministic small runs reproduce lineages; ablations measure whether inheritance improves efficiency and genuinely held-out performance. An evolutionary gain on a repeatedly viewed validation interval is insufficient.

## Phase 5 — Distributed training (v2.4)

**Estimated effort: 1–2 weeks after the local evolutionary loop works.**

Training a population is naturally parallel. A coordinator sends independent training-and-evaluation jobs to workers, each with its own seed and model copy. Workers return fitness metrics and compatible trained tensors; selection remains centralised.

Start locally with processes or a small job abstraction. Add a Ray backend once the serial version has passed the accounting and causality tests. A scheduler can distribute CPU simulations and GPU neural training across appropriate workers, with bounded memory, timeouts and failure retries. Pass dataset references or shared read-only arrays instead of repeatedly serialising the entire dataset.

Make job IDs deterministic and persist generation checkpoints atomically. Retry results must not be counted twice. Workers must not access the reserved dataset. Record hardware, runtime, dependency versions, total gradient steps and wall-clock time.

Compare one worker versus multiple workers on identical job sequences. Test crash recovery and compare scaling efficiency, not only elapsed time. Distributed compute can speed up experiments; it cannot make a weak signal more predictive or protect against increased multiple testing.

## Phase 6 — Portfolio manager and shadow trading (v2.5)

**Estimated effort: 2–3 weeks.**

Treat specialist policies as sources of proposals, not independent accounts drawing from the same capital without coordination. A central allocator uses a portfolio covariance estimate, liquidity limits and forecast uncertainty to combine them. The independent risk system can reject or scale any request.

Implement an event-driven shadow system using publicly available or appropriately authorised market observations. It calculates hypothetical orders and simulated fills without submitting orders to an exchange, and stores timestamped signals before the relevant future outcome is observed. Record data age, source outages, delays, costs, missed decisions and simulator reconciliation.

Add stale-data rejection, rate limiting, a kill state, reproducible restart, explicit recovery, position and margin checks. A paper account must stop placing hypothetical orders when required data or accounting state is invalid. Test fault injection, delayed candles, duplicate events and repeated shutdown/restart. Keep all credentials out of the repository; public historical research needs no trading credentials.

## Phase 7 — Evidence and go/no-go decision (v2.6)

**Estimated effort: 2–4 weeks of engineering and analysis, followed by a longer independent observation period.**

Freeze a small set of hypotheses before opening new final data. Compare the candidate with risk-equivalent long-only and signed passive strategies. Include conservative costs, funding, latency and liquidation scenarios. Report compounded results, drawdown, exposure, downside risk, turnover and uncertainty across seeds and market windows. Use block resampling or another method appropriate for dependent returns, and report sensitivity to multiple-testing choices.

A viable research candidate should show a robust advantage over simple comparators after costs, not only a smaller loss than a leveraged alternative or a large return in one fold. Results should remain credible under modest parameter perturbations and market changes. If this does not occur, retain the negative findings and simplify the research question.

Shadow performance should be evaluated for a predeclared period with decisions recorded prospectively. Even successful paper performance does not guarantee real fills, future returns or safety. Any discussion of actual trading is a separate decision outside this offline development roadmap.

## Priority and scope

The first implementation work should be the evaluation protocol, signed-position ledger and local Lamarckian loop. Only then distribute the computation and add shadow testing. Reusing the existing data validation, feature pipelines, model code and reporting machinery makes this an extension of v1 rather than another rebuild.

An initial v2 research prototype is a reasonable multi-week project; a fully validated system is a longer, open-ended research programme. Distributed training and leverage are capabilities to test, not reasons to expect the system to become profitable.
