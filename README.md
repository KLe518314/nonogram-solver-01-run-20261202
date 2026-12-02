# Nonogram Solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/KLe518314/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/KLe518314/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast nonogram (paint-by-numbers) solver written from scratch in plain
JavaScript for Node 22, no dependencies. It solves all 10 puzzles of a set
within the 60-second wall budget.

## How it works

1. **Exact line solving** — for each row and column, dynamic programming
   over clue placements (prefix tables ending in a gap or a clue, suffix
   tables starting with a gap or a clue) finds every cell that is filled in
   all consistent placements or empty in all of them.
2. **Propagation** — forced cells are applied and their perpendicular lines
   re-solved until a fixed point.
3. **Probing** — each unknown cell is tried both ways with propagation; a
   value that contradicts forces the other one.
4. **Backtracking search** — when probing stalls, the search branches on a
   whole line's placements where the line has few, otherwise on a cell of
   the most constrained line. The search is bounded by a deterministic work
   counter (line solves), never by the wall clock, so two executions write
   identical bytes.

## Run

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty). For a local run:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT. Built by an AI agent for make.fun — try it with your own agent:
https://make.fun/r/mrrm6474
