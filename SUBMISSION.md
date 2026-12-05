**Submission Header:** 3. Adversarial Market-Making Agent: Architect an automated market-making agent capable of executing profitable quoting strategies while remaining resilient against adverse selection and toxic order flow.
**Candidate Name:** Rudra Khale
**Institution & Roll Identifier:** VIT Vellore | 23BCT0244
**GitHub Repository Link:** https://github.com/RockRK2405/Yubi-Engineering-Campus-Challenge
**Target Commit Hash:** 7dfdf28ab0e50999474a4e9631610dac3ca120a2

## 1. Problem Definition
A market maker earns the spread from uninformed flow but loses to informed traders and snipers hitting stale quotes (adverse selection). It must stay profitable within hard risk limits against unseen adversaries and regimes.

## 2. Solution Approach
1. `make run` builds a container (only if all tests pass) and evaluates six strategies on 12 markets × 4 seeds, plus a shared-book tournament.
2. Markets hide a fundamental value; informed traders, snipers, spoofers, momentum traders and an HFT predator exploit stale quotes.
3. Output: dashboard, markdown, JSON with CIs and paired tests.

**Trade-offs:** defensive quoting gives up ~200 ticks in calm markets to save thousands in toxic ones; online estimation instead of fitted tables; Python over C++, since decisions take ~40 µs.

## 3. User Interface
`mmagent` CLI (`run`, `simulate -v` with decision journal, `tournament`, `benchmark`, `serve`) and an offline dashboard: tournament equity, an "agent anatomy" view through a flash crash, CI tables, invariant audit. A JSON-lines adapter bridges external gateways.

## 4. System Architecture & Technical Approach
* **Exchange:** integer ticks/units, exact integer cash; price-time CLOB (bisect-sorted price lists, FIFO deques); post-only, IOC, self-trade prevention, fees, rate limits.
* **Quoting:** Guéant–Lehalle–Fernandez-Tapia closed form; half-spread `c1+σc2/2`, inventory skew `−qσc2`; σ, A and κ estimated online.
* **Toxicity:** per-side markouts (with forgetting), VPIN, flow imbalance and vol-ratio fused by noisy-OR into [0,1]; drives widening, withdrawing the swept side and a jump circuit breaker. Book imbalance is discounted by a spoof "flicker" rate.
* **Meta-control:** EXP3 over four profiles; as an adversarial bandit its regret bound holds against adaptive opponents, unlike UCB.
* **Risk:** NORMAL/REDUCE_ONLY/HALTED modes, drawdown kill switch, IOC unwind, stateless pre-trade gate as last defence.
* **Evaluation:** per-component RNG streams make comparisons paired; P&L is marked to the hidden value, not the manipulable mid.

## 5. Invariants, Concurrency & Edge Conditions
Gate-guaranteed: |inventory| ≤ limit under worst-case fill of all resting orders and IOCs; post-only quotes; own bid < ask; taker orders only reduce inventory; price band, size and message limits; nothing risk-increasing while halted. Exchange: never crossed, FIFO, zero-sum position/cash/fees, no over-fills, no self-trades. Accounting: P&L = edge + inventory − fees exactly. Agents act sequentially in random order: no races.
91 Hypothesis-driven tests cover random order streams and gate batches, generated markets with random limits, empty books, extreme toxicity, crashes, spoofing, malformed adapter input, determinism. Evaluation re-audits conservation every 100 steps (8,928 audits, 0 failures).

## 6. Empirical Benchmarks
Environment: Python 3.12, x86-64; 4 seeds × 3000 steps; P&L in ticks·units.
| | Ours | GLFT | Fixed | A-S | Penny |
|---|---|---|---|---|---|
| Avg rank /12 scenarios | **1.83** | 2.58 | 5.50 | 4.75 | 4.58 |
| Profitable scenarios | **11** | 4 | 2 | 2 | 1 |
| Worst-scenario mean | **−6.6k** | −10.1k | −283k | −794k | −73k |
| Tournament avg rank | **1.42** | 1.58 | 4.58 | 3.33 | 4.08 |

Toxic/stress/volatile: we beat fixed-spread and A-S on 6/6 paired seeds (sign test p=0.03), and the naive quoter on unseen random markets. Ablation: EXP3 improves worst case (−6.6k vs −11.9k) but not average rank (1.75 without it). Decision latency p50 ≈ 40 µs, p99 ≈ 95 µs; matching engine ≈ 125k ops/s; evaluation 28 s (4 cores), 116 s (1 core), bit-identical.

## 7. Trade-Off Analysis & Scalability Limits
* Sorted price lists: O(1) best price, O(L) insertion; at 10× depth use a tick-indexed array.
* ~8k steps/s; at 10× agents/symbols CPython dispatch dominates. Remedy: Rust matching core behind the same interface, one process per symbol, agent logic vectorised across instruments.
* In-memory traces (O(T·agents)); stream to Parquet at 10× horizons.

## 8. AI Assistance Audit Log
Tool: Claude Code (Anthropic), used for design, code and tests; all output reviewed and benchmarked.
* **Self-referential pricing (major):** the generated agent computed mid, σ and imbalance from a book containing its own quotes; in thin markets it priced off itself and spiralled to a bid of 1,413,792 against a 40,223 value. Found by ranking worst fills vs. hidden value. Fix: external-book signals plus a %-of-price fat-finger cap; regression-tested.
* **Absorbing toxicity state:** one jump gave a bad markout; the agent widened, stopped getting fills, and the estimate never refreshed (toxicity stuck at 0.95, spotted on the dashboard). Fix: evidence decays to a neutral prior; markouts winsorised.
* **Gate exposure bug:** the generated gate assumed IOCs fill fully, understating worst-case exposure for later orders. Fix: track the reachable position interval (property-tested).
* **Simulator realism:** unprotected market orders swept stub quotes, inflating P&L. Fix: venue market-order protection.
