# Four-way agent comparison (v11, this turn)

Avg win rate per deck across the matrix, seats alternated:

| deck               | H-py  | H-rs  | L-py  | L-rs  |
|--------------------|-------|-------|-------|-------|
| Midrange Ankhena   | 54.0% | 50.4% | 49.4% | 32.9% |
| Enrage Legion      | 43.9% | 54.1% | 60.3% | 38.5% |
| Control Arcadia    | 56.9% | 43.3% | 43.6% | 90.1% |
| Aggro Legion       | 40.4% | 53.8% | 53.9% | 39.0% |

spread: H-py 16.5  H-rs 10.9  L-py 16.7  L-rs 57.2

## Findings
- Rust HeuristicPolicy: reasonable, close to Python heuristic in shape (10.9 vs 16.5pp).
- Rust LinearAgent: NOT broken (beats Rust heuristic with every deck, 61-98%), but
  diverges hard from Python LinearAgent. Rust has Control Arcadia BEST (90%);
  Python has it WORST (43.6%). Opposite best/worst decks.

## Diagnosis (not a crash; a behavior divergence)
Rust LinearAgent is genuinely stronger play than the Rust heuristic, and it leans
on the strong heuristic_block_plan used in its one-step-lookahead clone. Control
Arcadia is the deck that most rewards strong blocking + interaction, so under
Linear-vs-Linear it dominates (90%). Two plausible contributors:
  1. The lookahead's blocking (heuristic_block_plan) may over-value Arcadia's
     defense vs what real play/Python models.
  2. Broader candidate set (the guardrail) lets Arcadia find defensive lines the
     Python LinearAgent (bounded by the heuristic's pruned candidates) does not.

Python is NOT ground truth (its heuristic was shown unreliable), so matching it
is not the goal. But a 90% mirror-dominant deck is a red flag: likely the
one-step lookahead over-rewards board-stall states for Arcadia. Next: check
whether the LinearAgent lookahead/eval over-values defensive board states, and
whether the block model in the clone is unrealistically strong.
