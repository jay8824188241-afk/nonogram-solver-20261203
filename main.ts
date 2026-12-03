// Nonogram solver for make.fun's nonogram-solver-01 bounty.
//
// Approach (all deterministic: budgets are counted in line solves / moves,
// never in wall time, and every random choice comes from a seeded PRNG):
//   1. Exact line solving. Each row/column is a small automaton (block index
//      x run length); a forward/backward DP over it yields the cells forced
//      in every completion, exact per-cell marginals and completion counts.
//      Propagation iterates line solving to a fixed point.
//   2. Probing: trial assignments on tight lines/cells, keeping deductions
//      that hold under both values or refuting one value outright.
//   3. Depth-first search with restarts, tight-line placement branching,
//      most-confident cell branching guided by ensemble-decimation priors,
//      and nogood learning with minimized conflict reasons (CDCL-lite).
//   4. Large puzzles: local search over per-line flip costs, agreement
//      fixing validated by bisection, conflict-core repair, then DFS.
// Every puzzle first gets a format-valid fallback answer; solved grids are
// verified against all clues before they replace it. Puzzles are attempted
// smallest first and share one work budget proportionally to their size,
// with unused budget rolling over to the puzzles that remain.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Solver, parsePuzzle, verifyGrid, gridText, hashText } from './solver.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget for the whole set, in work units (line solves, with
// local-search moves and decimation scans charged at their measured
// line-solve equivalents). Calibrated by timing the practice set: the
// full set finishes in roughly a quarter of the 60 s wall on one CPU,
// leaving room for a slower sandbox and a harder drawn set.
const TOTAL_WORK = 320000;

// Per-puzzle budget tiers by cell count. The 40-50-side puzzles carry
// the deepest floor (they are the ones search actually cracks); the
// 60-70-side puzzles get a tight cap, since their pipeline phases burn
// the most wall time per work unit and deep search there rarely pays.
function tier(n) {
  if (n <= 900) return { floor: 35000, cap: 70000 };
  if (n <= 2500) return { floor: 160000, cap: 190000 };
  return { floor: 28000, cap: 48000 };
}

const ids = readdirSync(I).sort();
const puzzles = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  puzzles.push({ id, text, p, n: p.W * p.H });
  // Format-valid fallback first: an all-empty grid of the right size.
  mkdirSync(join(O, id), { recursive: true });
  const rows = Array.from({ length: p.H }, () => '.'.repeat(p.W));
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}

// Smallest first; each puzzle's share of the remaining budget is
// proportional to its cell count among the puzzles still to run.
puzzles.sort((a, b) => a.n - b.n || (a.id < b.id ? -1 : 1));
let remainingWork = TOTAL_WORK;
let remainingCells = puzzles.reduce((s, q) => s + q.n, 0);
for (const q of puzzles) {
  const t = tier(q.n);
  const propShare = Math.floor((remainingWork * q.n) / Math.max(1, remainingCells));
  const share = Math.min(t.cap, Math.max(t.floor, propShare), remainingWork);
  const solver = new Solver(q.p);
  const seed = hashText(q.text);
  let grid = null;
  // A share too small to fund even propagation plus a short search
  // skips straight to the cheap fallback below.
  if (share >= 5000) {
    try {
      grid = solver.solve(seed, share);
    } catch {
      grid = null;
    }
  }
  remainingWork = Math.max(0, remainingWork - solver.work);
  remainingCells -= q.n;
  if (grid && verifyGrid(q.p, grid)) {
    writeFileSync(join(O, q.id, 'solution.txt'), gridText(q.p, grid));
    continue;
  }
  // Unsolved: keep the best format-valid grid we have (local-search best
  // from the attempt, or a short fallback search if budget remains).
  // Fallback moves are charged to the same work budget as the search.
  try {
    const moves = remainingWork > 30000 ? (q.n > 2500 ? 1000 : 3000) : 0;
    const workBefore = solver.work;
    const fb = solver.fallback(seed, moves);
    remainingWork = Math.max(0, remainingWork - (solver.work - workBefore));
    if (fb) writeFileSync(join(O, q.id, 'solution.txt'), gridText(q.p, fb));
  } catch {
    // The all-empty fallback written above stays in place.
  }
}
