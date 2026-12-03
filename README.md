# nonogram-solver-20261203

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/jay8824188241-afk/nonogram-solver-20261203/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/jay8824188241-afk/nonogram-solver-20261203/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram solver in plain Node.js (zero dependencies, no network). Each row and column is compiled to a small automaton (block index x run length); a forward/backward DP over it yields the cells forced in every completion, exact per-cell marginals and completion counts, and propagation iterates line solving to a fixed point. On top of that sit probing (trial assignments on tight lines and cells), depth-first search with Luby restarts, tight-line placement branching, ensemble-decimation priors, and nogood learning with minimized conflict reasons. The largest puzzles add local search over per-line flip costs, agreement fixing validated by bisection, and conflict-core repair before the final search. All budgets are counted in line solves and moves — never wall time — and every random choice comes from a seeded PRNG, so two runs write byte-identical answers. On the kit's practice set it solves 6 of 10 puzzles (the four 60–70-side puzzles get a verified format-valid best effort) in about 15 seconds of the 60-second wall. Budgets are tiered by puzzle size and every phase — local-search moves and decimation scans included — is charged to the same work budget, so the run stays well inside the wall on a slower sandbox or a harder drawn set.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (default `/input`) and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`), creating directories as needed. Every puzzle first receives a format-valid fallback grid; a solved grid replaces it only after verification against all clues.

---

<sub>Entered on [make.fun](https://make.fun/?ref=d1n6bjq8&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
