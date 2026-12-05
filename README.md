# Adversarial Market-Making Agent (Yubi Engineering Challenge — Problem 3)

An automated market maker that quotes profitably while defending itself against
adverse selection and toxic order flow, plus everything needed to *prove* it:
an integer-exact matching engine, a hidden-value market full of adversaries,
a multi-seed statistical evaluation harness, a head-to-head tournament arena,
latency benchmarks and an interactive dashboard.

```bash
make run          # builds the container (runs all tests at build time) and runs the full evaluation
```

Output: `reports/dashboard.html` (open in a browser), `reports/summary.md`, `reports/results.json`.
The run takes **~30 s on 4 cores and ~2 min on 1 core** (`docker run --cpus=1`), plus a one-off build (~30 s).
Results are bit-identical regardless of core count (verified: Docker 1-core vs local 4-core).

---

## 1. Try it yourself

| Command | What it does |
|---|---|
| `make run` | Docker build (unit + property + invariant + adversarial tests must pass) → full evaluation → `reports/` |
| `make install && make local` | Same evaluation without Docker (`.venv` from the hash-locked lockfile) |
| `make quick` | 6 scenarios × 3 seeds smoke evaluation (~5 s) |
| `make test` | Full test-suite (~20 s) |
| `make simulate SCENARIO=flash_crash STRATEGY=adaptive SEED=3` | One market, full metric printout and the agent's decision journal |
| `make tournament` | All agents in **one** book across `regime_mix,toxic,stress` |
| `make bench` | Matching-engine and agent-decision latency percentiles |

Direct CLI (`PYTHONPATH=src python -m mmagent …`, or `docker run --rm mmagent:1.0.0 …`):

```bash
python -m mmagent scenarios                                       # list scenarios + strategies
python -m mmagent simulate --scenario random:77 --strategy adaptive,penny_jumper --csv trace.csv
python -m mmagent run --scenarios toxic,stress --strategies adaptive,fixed_spread --seeds 10
python -m mmagent tournament --scenarios stress --seeds 8 --field adaptive,glft_plain,penny_jumper
echo '{"type":"observation","t":1,"bids":[[9998,10]],"asks":[[10002,10]]}' | python -m mmagent serve
```

`random:<n>` generates an **out-of-sample market**: every parameter (price level 2k–50k ticks,
volatility regimes, jump/crash intensity, informed share, fees, adversary mix) is drawn from seed *n*.

## 2. Architectural execution flow

### 2.1 Simulation step (ordering is what creates adverse selection)

```
for t in 1..T:
  1. hidden fundamental V_t moves      regime-switching jump-diffusion, random flash crash
  2. FAST adversaries act on V_t       latency arbitrageur snipes quotes left stale by step 1
  3. environment traders (random order) noise · informed · momentum · spoofer · predator · background LPs
  4. market makers (random order)      Observation(public book, anonymous tape, own fills) -> actions
  5. recorder + optional exchange audit (conservation, book structure, open-order index)
```

Agents never see `V`, trader identities or counterparties. Every component draws from its own RNG
stream keyed by `(seed, name)`, so strategies are compared on identical markets (common random numbers).

### 2.2 The agent: perceive → decide → guard → act

```
Observation ─► [1 Perception]  SignalEngine (external book only): EWMA vol + jump detector, online A & κ
            │                  fill-intensity, trade-flow imbalance, spoof-discounted book imbalance, VPIN
            │                  ToxicityDetector: per-side markouts (with forgetting) + ex-ante flow toxicity
            ├► [2 Meta-control] EXP3 adversarial bandit chooses a quoting profile every 50 steps
            ├► [3 Planning]     GLFT closed form (half-spread + inventory skew) + bounded overlays:
            │                  toxicity widening, side-specific widening/withdrawal, flow alpha, circuit breaker
            ├► [4 Risk]         modes NORMAL / REDUCE_ONLY / HALTED, drawdown kill switch, IOC unwind
            ├► [5 Execution]    minimal diff vs live orders (keeps queue priority, cancels before places)
            └► [6 Pre-trade gate] stateless, independent enforcement of every hard invariant ─► actions
```

### 2.3 Repository layout

```
src/mmagent/
  core/      types.py (integer ticks/units), orderbook.py (CLOB), exchange.py (accounts, fees, feeds, limits)
  market/    fundamental.py, traders.py (8 participant types), scenarios.py, simulator.py
  agent/     signals.py, toxicity.py, pricing.py (GLFT), risk.py (modes + gate), execution.py,
             meta.py (EXP3), adaptive_mm.py (orchestrator), baselines.py, base.py (Strategy protocol)
  eval/      metrics.py, runner.py, tournament.py, benchmark.py, report.py (dashboard)
  adapters/  jsonl.py  (stdin/stdout bridge for an external tournament gateway)
  cli.py
tests/       unit, Hypothesis property tests, end-to-end invariants, adversarial statistics
```

## 3. Guaranteed invariants (and where they are proven)

| Invariant | Enforced by | Test |
|---|---|---|
| Book never crossed; strict price-time FIFO; level aggregates exact | `OrderBook` | `test_orderbook*.py` (Hypothesis, 300 random op sequences) |
| Zero-sum conservation of position, cash, fees (exact integers) | `Exchange._settle` | property tests + live audits every 100 steps in every evaluation run |
| No over-fill / double fill; cancelled orders never fill; no self-trades | `OrderBook.submit` (STP cancel-resting) | `test_orderbook_properties.py` |
| \|inventory\| ≤ max_position under worst-case fills of all resting orders | `PreTradeGate` (I1) | `test_risk_execution.py` (600 random batches), `test_agent_invariants.py` |
| Passive quotes post-only; own bid < own ask | gate I2/I3 | same + 0 crossed steps in all 288 evaluation runs |
| Taker orders only reduce \|inventory\| and never flip it | gate I5 | gate property test, end-to-end fill audit |
| Fat-finger band, size limits, message rate | gate I4/I6 | unit + property tests |
| No risk-increasing orders while HALTED; kill switch after drawdown | `RiskManager` + gate I7 | `test_kill_switch_*` |
| Signals never use own quotes or hidden data | `external_book`, `Observation` | `test_signals_do_not_price_off_own_quotes`, `test_observation_has_no_hidden_fields` |
| P&L = edge + inventory − fees exactly | `metrics.pnl_decomposition` | `test_pnl_decomposition_is_an_exact_identity` |
| Determinism (same seed ⇒ identical run) | seeded streams | `test_determinism_*`, `test_agent_is_deterministic` |

## 4. Scenario library

`calm`, `volatile`, `trending` (inventory trap with momentum herding), `toxic` (heavy informed flow +
snipers), `flash_crash` (randomly-timed crash + rebound), `spoofing` (layering manipulator),
`regime_mix` (Markov switching, every adversary), `stress` (everything at once), `random:<n>`.

## 5. Headline results (`make run`, 4 seeds × 3000 steps, P&L in ticks·units marked to the hidden value)

| | Adaptive (ours) | Ours w/o EXP3 (ablation) | GLFT plain | Fixed spread | Avellaneda–Stoikov | Penny jumper |
|---|---|---|---|---|---|---|
| Avg rank over 12 scenarios (of 6) | 1.83 | **1.75** | 2.58 | 5.50 | 4.75 | 4.58 |
| Scenarios won | **6** | 4 | 2 | 0 | 0 | 0 |
| Scenarios profitable | **11/12** | 10/12 | 4/12 | 2/12 | 2/12 | 1/12 |
| Worst scenario mean P&L | **−6.6k** | −11.9k | −10.1k | −283k | −794k | −73k |
| Tournament avg rank (12 matches, one book) | **1.42** | – | 1.58 | 4.58 | 3.33 | 4.08 |

The EXP3 meta-controller is kept because it buys a better worst case and more scenario wins; the
ablation shows it does not improve average rank (1.83 vs 1.75), which we report as-is.
Agent decision latency p50 ≈ 40 µs, p99 ≈ 95 µs (pure Python); matching engine ≈ 125–150k ops/s.
Full tables with confidence intervals and paired significance tests: `reports/dashboard.html`.

## 6. Reproducibility

* Base image pinned by digest; dependencies pinned **with hashes** (`requirements.lock`,
  installed with `pip --require-hashes --only-binary=:all:`); runtime dependency is only `numpy`.
* `PYTHONHASHSEED=0`, Hypothesis `derandomize` profile in the container, all randomness seeded.
* The image cannot be built unless the full test-suite passes.

## 7. External tournament integration

The agent is a pure `Observation → actions` object (`agent/base.py`). `mmagent serve` speaks a documented
JSON-lines protocol on stdin/stdout (see `adapters/jsonl.py`), so connecting to a live venue only needs a
thin translator to that venue's wire format; the risk gate runs inside the agent, so its guarantees hold
whatever the transport.
