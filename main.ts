// Nonogram solver — written from scratch for the make.fun
// nonogram-solver-01-run-20261202 bounty.
//
// Method (first principles, no borrowed solver code):
//  1. Exact line solving by dynamic programming over clue placements:
//     for each row/column, prefix tables (A: ends with a gap, B: ends with
//     a clue) and suffix tables (C: starts with a gap, D: starts with a
//     clue) enumerate every placement consistent with the cells known so
//     far. A cell is forced filled when every consistent placement covers
//     it, forced empty when none does.
//  2. Constraint propagation: forced cells are applied and their
//     perpendicular lines re-solved until a fixed point.
//  3. Probing: try each unknown cell both ways with propagation; a value
//     that contradicts forces the other one. This cracks most puzzles
//     without branching.
//  4. Depth-first search guided by loopy belief propagation: each row
//     and column is a factor in a binary Markov random field, and the
//     marginals from a weighted line DP rank the unknown cells by
//     certainty; the search fixes the most certain cell to its likelier
//     value first. A branch may spend only a bounded number of fresh
//     nodes before it is abandoned (iterative deepening grows the bound),
//     so one wrong confident guess cannot consume the whole budget.
//     Probing and whole-line placement branching remain as fallbacks
//     when belief propagation is unavailable. Search is bounded by
//     deterministic counters (line solves and nodes), never by the wall
//     clock, so two executions write identical bytes.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one line of
//         block lengths per row, then per column; an empty clue is "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled,
//         '.' empty. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
//         directories (used for local runs).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic work budget, shared across the whole set: every line solve
// (full DP or fast-path check) counts one unit. Search stops cleanly when
// the budget is spent, so the run stays inside the wall limit on a slower
// machine and stays byte-identical between executions.
const WORK_BUDGET = 1200000;

// Each puzzle gets at most this much fresh work, so one hard puzzle cannot
// starve the rest of the set; the global WORK_BUDGET still caps the total.
const PER_PUZZLE_BUDGET = 600000;

// A line is branched on only when its consistent placements number at most
// this many; more placements than that, and the search tries a tighter line.
const BRANCH_CAP = 64;

// How many unknown cells one probing call tries (most constrained first)
// before the search branches instead of probing further.
const PROBE_BATCH = 48;

// Belief propagation (loopy BP) over the grid: rows and columns are
// factors, cells binary variables. Iterations and damping are fixed, so
// the run is deterministic.
const BP_ITERATIONS = 40;
const BP_REFRESH_ITERATIONS = 25;
const BP_DAMPING = 0.5;
// Re-run BP while the most certain remaining cell is less certain than this.
const BP_REFRESH_CERTAINTY = 0.35;
// At most this many BP runs per puzzle (the first plus refreshes).
const BP_MAX_RUNS = 5;

class LineSolver {
  // Reusable scratch, sized for the largest line of the puzzle.
  constructor(maxN, maxK) {
    const w = maxN + 1;
    const size = (maxK + 1) * w;
    this.w = w;
    this.A = new Uint8Array(size);
    this.B = new Uint8Array(size);
    this.C = new Uint8Array(size);
    this.D = new Uint8Array(size);
    this.notEmpty = new Uint16Array(maxN + 1);
    this.diff = new Int16Array(maxN + 1);
    this.maybeEmpty = new Uint8Array(maxN);
    this.line = new Int8Array(maxN);
  }

  // Compute the prefix/suffix placement tables for one line. Returns false
  // when the line has no consistent completion. The tables stay on `this`
  // for the caller to reuse (enumeration reads A and C).
  computeTables(line, clues) {
    const n = line.length;
    const k = clues.length;
    const w = this.w;
    const { A, B, C, D, notEmpty } = this;
    notEmpty[0] = 0;
    for (let i = 0; i < n; i++) notEmpty[i + 1] = notEmpty[i] + (line[i] !== EMPTY ? 1 : 0);
    A.fill(0, 0, (k + 1) * w);
    B.fill(0, 0, (k + 1) * w);
    C.fill(0, 0, (k + 1) * w);
    D.fill(0, 0, (k + 1) * w);
    A[0] = 1;
    for (let p = 1; p <= n; p++) A[p] = A[p - 1] && line[p - 1] !== FILLED ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clues[j - 1];
      const base = j * w;
      const prev = (j - 1) * w;
      for (let p = 1; p <= n; p++) {
        if ((A[base + p - 1] || B[base + p - 1]) && line[p - 1] !== FILLED) A[base + p] = 1;
        if (p - b >= 0 && notEmpty[p] - notEmpty[p - b] === b && A[prev + p - b]) B[base + p] = 1;
      }
    }
    C[k * w + n] = 1;
    for (let p = n - 1; p >= 0; p--) C[k * w + p] = C[k * w + p + 1] && line[p] !== FILLED ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clues[j];
      const base = j * w;
      const next = (j + 1) * w;
      for (let p = n - 1; p >= 0; p--) {
        if ((C[base + p + 1] || D[base + p + 1]) && line[p] !== FILLED) C[base + p] = 1;
        if (p + b <= n && notEmpty[p + b] - notEmpty[p] === b && C[next + p + b]) D[base + p] = 1;
      }
    }
    return !!(A[k * w + n] || B[k * w + n]);
  }

  // Enumerate every full placement of the line consistent with its known
  // cells, up to `cap` placements. Returns the placements (each an
  // Int8Array of EMPTY/FILLED), or null when there are more than `cap`.
  enumerate(line, clues, cap) {
    const n = line.length;
    const k = clues.length;
    if (!this.computeTables(line, clues)) return [];
    const w = this.w;
    const { A, C, notEmpty } = this;
    const starts = [];
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      const list = [];
      for (let s = 0; s + b <= n; s++) {
        if (A[j * w + s] && notEmpty[s + b] - notEmpty[s] === b && C[(j + 1) * w + s + b]) list.push(s);
      }
      starts.push(list);
    }
    const out = [];
    const assign = new Int8Array(n); // blocks marked FILLED, gaps EMPTY
    const rec = (j, minStart) => {
      if (out.length > cap) return;
      if (j === k) {
        for (let p = minStart; p < n; p++) if (line[p] === FILLED) return;
        out.push(assign.slice());
        return;
      }
      const b = clues[j];
      for (const s of starts[j]) {
        if (s < minStart) continue;
        let ok = true;
        for (let p = minStart; p < s; p++) {
          if (line[p] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (let p = s; p < s + b; p++) assign[p] = FILLED;
        rec(j + 1, s + b + 1);
        for (let p = s; p < s + b; p++) assign[p] = EMPTY;
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  // Solve one line in place of `src` (length n, values UNKNOWN/EMPTY/FILLED)
  // against `clues`. Returns:
  //   null  — the line has no consistent completion (contradiction);
  //   array — [index, value] pairs forced by this line (possibly empty).
  solve(src, clues) {
    const n = src.length;
    const k = clues.length;
    const w = this.w;
    const { A, B, C, D, notEmpty, diff, maybeEmpty, line } = this;
    for (let i = 0; i < n; i++) line[i] = src[i];

    // Fast path: a fully known line is checked directly against its clues.
    let unknowns = 0;
    for (let i = 0; i < n; i++) if (line[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) {
      let ci = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        const filled = i < n && line[i] === FILLED;
        if (filled) {
          run++;
        } else if (run > 0) {
          if (ci >= k || clues[ci] !== run) return null;
          ci++;
          run = 0;
        }
      }
      return ci === k ? [] : null;
    }

    // Prefix sums: notEmpty[i] counts cells in [0, i) that may be filled.
    // NOTE: pass a subarray of exactly n cells — this.line is sized for
    // the puzzle's longest line and may hold stale cells past n.
    if (!this.computeTables(line.subarray(0, n), clues)) return null;

    // Possibly filled: for each clue, every start that can belong to a full
    // placement marks its span; a difference array turns spans into counts.
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      const aBase = j * w;
      const cBase = (j + 1) * w;
      for (let s = 0; s + b <= n; s++) {
        if (A[aBase + s] && notEmpty[s + b] - notEmpty[s] === b && C[cBase + s + b]) {
          diff[s]++;
          diff[s + b]--;
        }
      }
    }

    // Possibly empty: cell c can sit in the gap between clue j-1 and clue j.
    maybeEmpty.fill(0, 0, n);
    for (let j = 0; j <= k; j++) {
      const fBase = j * w;
      for (let c = 0; c < n; c++) {
        if (!maybeEmpty[c] && (A[fBase + c] || B[fBase + c]) && (C[fBase + c + 1] || D[fBase + c + 1])) {
          maybeEmpty[c] = 1;
        }
      }
    }

    const forced = [];
    let cover = 0;
    for (let c = 0; c < n; c++) {
      cover += diff[c];
      if (line[c] !== UNKNOWN) continue;
      const canFill = cover > 0;
      const canEmpty = maybeEmpty[c] === 1;
      if (!canFill && !canEmpty) return null;
      if (canFill && !canEmpty) forced.push([c, FILLED]);
      else if (canEmpty && !canFill) forced.push([c, EMPTY]);
    }
    return forced;
  }
}

// Weighted line DP: the same prefix/suffix placement tables as LineSolver,
// but with real-valued weights, computing each cell's marginal probability
// of being filled or empty over all consistent placements, weighted by the
// incoming messages. Used by belief propagation.
class WeightedLine {
  constructor(maxN, maxK) {
    const w = maxN + 1;
    const size = (maxK + 1) * w;
    this.w = w;
    this.A = new Float64Array(size);
    this.B = new Float64Array(size);
    this.C = new Float64Array(size);
    this.D = new Float64Array(size);
    this.preF = new Float64Array(maxN + 1);
    this.effF = new Float64Array(maxN);
    this.effE = new Float64Array(maxN);
    this.diff = new Float64Array(maxN + 1);
    this.pFill = new Float64Array(maxN);
    this.pEmpty = new Float64Array(maxN);
  }

  // line: Int8Array; clues; wF/wE: Float64Array(n) incoming weights in (0, 1].
  // Returns false when the line has no consistent completion; otherwise
  // fills pFill/pEmpty with the marginal probabilities (they sum to 1).
  marginals(line, clues, wF, wE) {
    const n = line.length;
    const k = clues.length;
    const w = this.w;
    const { A, B, C, D, preF, effF, effE, diff, pFill, pEmpty } = this;
    const EPS = 1e-12;
    for (let i = 0; i < n; i++) {
      effF[i] = line[i] === EMPTY ? EPS : Math.max(wF[i], EPS);
      effE[i] = line[i] === FILLED ? EPS : Math.max(wE[i], EPS);
    }
    preF[0] = 1;
    for (let i = 0; i < n; i++) preF[i + 1] = preF[i] * effF[i];
    A.fill(0, 0, (k + 1) * w);
    B.fill(0, 0, (k + 1) * w);
    C.fill(0, 0, (k + 1) * w);
    D.fill(0, 0, (k + 1) * w);
    A[0] = 1;
    for (let p = 1; p <= n; p++) A[p] = A[p - 1] * effE[p - 1];
    for (let j = 1; j <= k; j++) {
      const b = clues[j - 1];
      const base = j * w;
      const prev = (j - 1) * w;
      for (let p = 1; p <= n; p++) {
        A[base + p] = (A[base + p - 1] + B[base + p - 1]) * effE[p - 1];
        if (p - b >= 0) B[base + p] = A[prev + p - b] * (preF[p] / preF[p - b]);
      }
    }
    C[k * w + n] = 1;
    for (let p = n - 1; p >= 0; p--) C[k * w + p] = C[k * w + p + 1] * effE[p];
    for (let j = k - 1; j >= 0; j--) {
      const b = clues[j];
      const base = j * w;
      const next = (j + 1) * w;
      for (let p = n - 1; p >= 0; p--) {
        C[base + p] = (C[base + p + 1] + D[base + p + 1]) * effE[p];
        if (p + b <= n) D[base + p] = C[next + p + b] * (preF[p + b] / preF[p]);
      }
    }
    const Z = A[k * w + n] + B[k * w + n];
    if (!(Z > 0)) return false;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      const aBase = j * w;
      const cBase = (j + 1) * w;
      for (let s = 0; s + b <= n; s++) {
        const v = A[aBase + s] * (preF[s + b] / preF[s]) * C[cBase + s + b];
        if (v > 0) {
          diff[s] += v;
          diff[s + b] -= v;
        }
      }
    }
    let cover = 0;
    for (let c = 0; c < n; c++) {
      cover += diff[c];
      // Marginals are probabilities; clamp away floating-point drift so a
      // slightly negative value cannot poison the next message.
      pFill[c] = Math.min(1, Math.max(0, cover / Z));
      let pe = 0;
      for (let j = 0; j <= k; j++) {
        const f = A[j * w + c] + B[j * w + c];
        const e = C[j * w + c + 1] + D[j * w + c + 1];
        pe += f * e;
      }
      pEmpty[c] = Math.min(1, Math.max(0, (effE[c] * pe) / Z));
    }
    return true;
  }
}

// Loopy belief propagation over one puzzle's grid: each row and column is a
// factor, each cell a binary variable. Row factors send messages to cells
// from the column messages and vice versa, damped, for a fixed number of
// iterations. Returns a Float64Array of P(cell filled) per cell, or null
// when a line is unsatisfiable under the current grid. The run is fully
// deterministic: fixed iteration count, no clock, no randomness.
function beliefPropagation(puzzle, grid, iterations, work) {
  const { W, H } = puzzle;
  const N = W * H;
  const wl = puzzle.wl;
  const msgR = new Float64Array(2 * N).fill(0.5);
  const msgC = new Float64Array(2 * N).fill(0.5);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  for (let it = 0; it < iterations; it++) {
    // Stop early when the work budget is spent; the messages so far still
    // give usable (if less converged) marginals.
    if (work.used > work.budget) break;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const gi = r * W + c;
        wF[c] = msgC[2 * gi];
        wE[c] = msgC[2 * gi + 1];
        line[c] = grid[gi];
      }
      work.used += 3;
      if (!wl.marginals(line.subarray(0, W), puzzle.rowClues[r], wF, wE)) return null;
      for (let c = 0; c < W; c++) {
        const gi = r * W + c;
        // Outgoing message: divide out the incoming weight, normalize,
        // and clamp into (0,1) so numerical drift cannot push a message
        // negative or above 1 (an invalid weight makes the next line's
        // weighted DP report no consistent placement).
        let nf = wl.pFill[c] / Math.max(wF[c], 1e-12);
        let ne = wl.pEmpty[c] / Math.max(wE[c], 1e-12);
        if (!(nf > 0)) nf = 0;
        if (!(ne > 0)) ne = 0;
        const s = nf + ne;
        if (s > 0) {
          nf /= s;
          ne /= s;
        } else {
          nf = 0.5;
          ne = 0.5;
        }
        nf = Math.min(1 - 1e-9, Math.max(1e-9, nf));
        ne = Math.min(1 - 1e-9, Math.max(1e-9, ne));
        msgR[2 * gi] = (1 - BP_DAMPING) * msgR[2 * gi] + BP_DAMPING * nf;
        msgR[2 * gi + 1] = (1 - BP_DAMPING) * msgR[2 * gi + 1] + BP_DAMPING * ne;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const gi = r * W + c;
        wF[r] = msgR[2 * gi];
        wE[r] = msgR[2 * gi + 1];
        line[r] = grid[gi];
      }
      work.used += 3;
      if (!wl.marginals(line.subarray(0, H), puzzle.colClues[c], wF, wE)) return null;
      for (let r = 0; r < H; r++) {
        const gi = r * W + c;
        let nf = wl.pFill[r] / Math.max(wF[r], 1e-12);
        let ne = wl.pEmpty[r] / Math.max(wE[r], 1e-12);
        if (!(nf > 0)) nf = 0;
        if (!(ne > 0)) ne = 0;
        const s = nf + ne;
        if (s > 0) {
          nf /= s;
          ne /= s;
        } else {
          nf = 0.5;
          ne = 0.5;
        }
        nf = Math.min(1 - 1e-9, Math.max(1e-9, nf));
        ne = Math.min(1 - 1e-9, Math.max(1e-9, ne));
        msgC[2 * gi] = (1 - BP_DAMPING) * msgC[2 * gi] + BP_DAMPING * nf;
        msgC[2 * gi + 1] = (1 - BP_DAMPING) * msgC[2 * gi + 1] + BP_DAMPING * ne;
      }
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const f = msgR[2 * i] * msgC[2 * i];
    const e = msgR[2 * i + 1] * msgC[2 * i + 1];
    belief[i] = f / (f + e);
  }
  return belief;
}

class Puzzle {
  constructor(width, height, rowClues, colClues, work) {
    this.W = width;
    this.H = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.work = work; // shared { used, budget, aborted }
    this.ls = new LineSolver(Math.max(width, height), Math.max(...rowClues.map((c) => c.length), ...colClues.map((c) => c.length)));
    this.wl = new WeightedLine(Math.max(width, height), Math.max(...rowClues.map((c) => c.length), ...colClues.map((c) => c.length)));
    this.scratch = new Int8Array(Math.max(width, height));
    this.belief = null; // last belief-propagation marginals for this puzzle
    this.bpRuns = 0; // BP runs used on this puzzle (first run plus refreshes)
    this.nodesUsed = 0; // shared node counter for the current attempt
    this.branchNodeLimit = 400; // max fresh nodes one branch may spend
  }

  // Extract a line's cells into scratch and return it.
  rowLine(grid, r) {
    const s = this.scratch;
    const base = r * this.W;
    for (let c = 0; c < this.W; c++) s[c] = grid[base + c];
    return s.subarray(0, this.W);
  }

  colLine(grid, c) {
    const s = this.scratch;
    for (let r = 0; r < this.H; r++) s[r] = grid[r * this.W + c];
    return s.subarray(0, this.H);
  }

  // Propagate to a fixed point. `seedIds` (line ids) starts the queue; when
  // omitted every line is queued. Returns 'solved' | 'stalled' |
  // 'contradiction'. A probe trial seeds only the changed cell's row and
  // column, since the rest of the grid is already at a fixed point.
  propagate(grid, seedIds) {
    const { W, H } = this;
    const total = H + W;
    const queue = [];
    const inQueue = new Uint8Array(total);
    const seeds = seedIds ?? Array.from({ length: total }, (_, i) => i);
    for (const i of seeds) {
      queue.push(i);
      inQueue[i] = 1;
    }
    let head = 0;
    let unknowns = W * H;
    for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) unknowns--;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      let line;
      let clues;
      let isRow;
      if (id < H) {
        line = this.rowLine(grid, id);
        clues = this.rowClues[id];
        isRow = true;
      } else {
        line = this.colLine(grid, id - H);
        clues = this.colClues[id - H];
        isRow = false;
      }
      this.work.used++;
      if (this.work.used > this.work.budget) {
        this.work.aborted = true;
        return 'contradiction';
      }
      const forced = this.ls.solve(line, clues);
      if (forced === null) return 'contradiction';
      for (const [idx, value] of forced) {
        const gi = isRow ? id * W + idx : idx * W + (id - H);
        if (grid[gi] !== UNKNOWN) {
          if (grid[gi] !== value) return 'contradiction';
          continue;
        }
        grid[gi] = value;
        unknowns--;
        const other = isRow ? H + idx : idx;
        if (!inQueue[other]) {
          queue.push(other);
          inQueue[other] = 1;
        }
      }
    }
    return unknowns === 0 ? 'solved' : 'stalled';
  }

  // Probing (trial and error): try up to `maxCells` unknown cells, most
  // constrained first, both values with propagation on a copy. A value
  // that contradicts forces the other one in the real grid; a trial that
  // completes solves the puzzle. Returns 'solved' | 'progress' (a cell
  // was forced; call again after re-propagating) | 'stalled' (the batch
  // ran out with no force) | 'contradiction' | 'aborted'.
  probe(grid, maxCells) {
    const { W, H } = this;
    const rowUnk = new Int16Array(H);
    const colUnk = new Int16Array(W);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] === UNKNOWN) {
          rowUnk[r]++;
          colUnk[c]++;
        }
      }
    }
    const cells = [];
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] === UNKNOWN) cells.push([Math.min(rowUnk[r], colUnk[c]), r, c]);
      }
    }
    if (cells.length === 0) return 'solved';
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    let tried = 0;
    for (const [, r, c] of cells) {
      if (tried >= maxCells) break;
      const gi = r * W + c;
      if (grid[gi] !== UNKNOWN) continue;
      tried++;
      for (const value of [FILLED, EMPTY]) {
        const trial = grid.slice();
        trial[gi] = value;
        const st = this.propagate(trial, [r, H + c]);
        if (this.work.aborted) return 'aborted';
        if (st === 'solved') {
          grid.set(trial);
          return 'solved';
        }
        if (st === 'contradiction') {
          const other = value === FILLED ? EMPTY : FILLED;
          grid[gi] = other;
          const st2 = this.propagate(grid, [r, H + c]);
          if (this.work.aborted) return 'aborted';
          if (st2 === 'contradiction') return 'contradiction';
          if (st2 === 'solved') return 'solved';
          return 'progress';
        }
      }
    }
    return 'stalled';
  }

  // Pick the unknown cell of the line (row or column) with the fewest
  // unknown cells; deterministic tie-break by line order, then position.
  pickCell(grid) {
    const { W, H } = this;
    let bestLine = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    for (let r = 0; r < H; r++) {
      let count = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) if (grid[base + c] === UNKNOWN) count++;
      if (count > 0 && count < bestCount) {
        bestCount = count;
        bestLine = r;
        bestIsRow = true;
      }
    }
    for (let c = 0; c < W; c++) {
      let count = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) count++;
      if (count > 0 && count < bestCount) {
        bestCount = count;
        bestLine = c;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return -1;
    if (bestIsRow) {
      const base = bestLine * W;
      for (let c = 0; c < W; c++) if (grid[base + c] === UNKNOWN) return base + c;
    } else {
      for (let r = 0; r < H; r++) if (grid[r * W + bestLine] === UNKNOWN) return r * W + bestLine;
    }
    return -1;
  }

  // Find a line to branch on: the line (row or column) with the fewest
  // unknown cells whose consistent placements number between 2 and
  // BRANCH_CAP. Returns { isRow, index, placements } or null.
  findBranch(grid) {
    const { W, H } = this;
    const lines = [];
    for (let r = 0; r < H; r++) {
      let count = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) if (grid[base + c] === UNKNOWN) count++;
      if (count > 0) lines.push([count, true, r]);
    }
    for (let c = 0; c < W; c++) {
      let count = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) count++;
      if (count > 0) lines.push([count, false, c]);
    }
    lines.sort((a, b) => a[0] - b[0]);
    for (const [, isRow, index] of lines) {
      const line = isRow ? this.rowLine(grid, index) : this.colLine(grid, index);
      const clues = isRow ? this.rowClues[index] : this.colClues[index];
      this.work.used++;
      if (this.work.used > this.work.budget) {
        this.work.aborted = true;
        return null;
      }
      const placements = this.ls.enumerate(line, clues, BRANCH_CAP);
      if (placements === null) continue; // too many placements: try another line
      if (placements.length === 0) return { contradiction: true };
      if (placements.length === 1) continue; // propagation would have forced it
      return { isRow, index, placements };
    }
    return null;
  }

  // Pick the next branching cell from belief propagation: the unknown cell
  // whose marginal is most certain, with its likelier value. Runs BP when
  // there are no beliefs yet, and refreshes them (bounded) when the most
  // certain remaining cell is unsure. Returns { cell, value } or null when
  // BP is unavailable or no cell is unknown.
  bpPick(grid) {
    const { W, H } = this;
    const N = W * H;
    let best = -1;
    let bestCell = -1;
    let bestValue = FILLED;
    if (this.belief) {
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const d = Math.abs(this.belief[i] - 0.5);
        if (d > best) {
          best = d;
          bestCell = i;
          bestValue = this.belief[i] >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (!this.belief || best < BP_REFRESH_CERTAINTY) {
      if (this.bpRuns >= BP_MAX_RUNS || this.work.aborted) {
        if (!this.belief) return null;
      } else {
        const iterations = this.bpRuns === 0 ? BP_ITERATIONS : BP_REFRESH_ITERATIONS;
        this.bpRuns++;
        const fresh = beliefPropagation(this, grid, iterations, this.work);
        if (fresh) this.belief = fresh;
        if (!this.belief) return null;
        best = -1;
        bestCell = -1;
        for (let i = 0; i < N; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const d = Math.abs(this.belief[i] - 0.5);
          if (d > best) {
            best = d;
            bestCell = i;
            bestValue = this.belief[i] >= 0.5 ? FILLED : EMPTY;
          }
        }
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, value: bestValue };
  }

  // Depth-first search with propagation and belief-propagation-guided
  // branching. `limit` is the absolute node-counter ceiling for this
  // subtree (the lesser of the attempt's global cap and the current
  // branch's node allowance). Each branch may spend at most
  // branchNodeLimit fresh nodes, measured as a delta from the shared
  // counter when the branch starts — so a wrong early guess is abandoned
  // cheaply instead of consuming the whole budget, and the allowance does
  // not shrink with depth. `seedIds` seeds the first propagation with
  // only the lines that changed since the parent (a child differs by one
  // cell, so its row and column). Returns { status, grid? }:
  // 'solved' with a solution grid, 'none' when the subtree provably has
  // none, 'budget' when a node limit ran out (inconclusive), 'work' when
  // the work budget ran out.
  search(grid, seedIds, limit) {
    this.nodesUsed++;
    if (this.nodesUsed > limit) return { status: 'budget' };
    const status = this.propagate(grid, seedIds);
    if (status === 'solved') return { status: 'solved', grid };
    // propagate reports a work-budget overrun as 'contradiction' too, so
    // check the abort flag first.
    if (this.work.aborted) return { status: 'work' };
    if (status === 'contradiction') return { status: 'none' };
    const pick = this.bpPick(grid);
    let options = null;
    if (pick) {
      const r = Math.floor(pick.cell / this.W);
      const c = pick.cell % this.W;
      options = [pick.value, 1 - pick.value].map((value) => {
        const next = grid.slice();
        next[pick.cell] = value;
        return { grid: next, seed: [r, this.H + c] };
      });
    } else {
      // BP unavailable: fall back to probing, then line/cell branching.
      for (;;) {
        const ps = this.probe(grid, PROBE_BATCH);
        if (ps === 'solved') return { status: 'solved', grid };
        if (ps === 'contradiction') return { status: 'none' };
        if (ps === 'aborted' || this.work.aborted) return { status: 'work' };
        if (ps === 'progress') continue;
        break;
      }
      const branch = this.findBranch(grid);
      if (branch && branch.contradiction) return { status: 'none' };
      if (this.work.aborted) return { status: 'work' };
      if (branch) {
        options = branch.placements.map((placement) => {
          const next = grid.slice();
          if (branch.isRow) {
            const base = branch.index * this.W;
            for (let i = 0; i < placement.length; i++) {
              if (next[base + i] === UNKNOWN) next[base + i] = placement[i];
            }
          } else {
            for (let rr = 0; rr < placement.length; rr++) {
              const gi = rr * this.W + branch.index;
              if (next[gi] === UNKNOWN) next[gi] = placement[rr];
            }
          }
          return { grid: next, seed: null };
        });
      } else {
        const cell = this.pickCell(grid);
        if (cell < 0) return { status: 'solved', grid };
        const r = Math.floor(cell / this.W);
        const c = cell % this.W;
        options = [FILLED, EMPTY].map((value) => {
          const next = grid.slice();
          next[cell] = value;
          return { grid: next, seed: [r, this.H + c] };
        });
      }
    }
    // Try the options in order. Each gets its own fresh-node allowance,
    // capped by the subtree ceiling.
    let anyBudget = false;
    for (const opt of options) {
      const optLimit = Math.min(limit, this.nodesUsed + this.branchNodeLimit);
      const r = this.search(opt.grid, opt.seed, optLimit);
      if (r.status === 'solved') return r;
      if (r.status === 'work') return r;
      if (r.status === 'budget') anyBudget = true;
      // 'none' means this option is proven impossible; try the next.
    }
    return { status: anyBudget ? 'budget' : 'none' };
  }

  solve() {
    // Iterative deepening on the node limits: a wrong early guess can
    // only spend its branch allowance, so a small allowance first keeps
    // the cost of a mistake low; a bigger allowance retries when the
    // search ran out of nodes. Two attempts: the first covers every
    // puzzle whose correct path is short, the second is effectively
    // unbounded, so a hard puzzle whose correct path is long (tens of
    // thousands of nodes) can still finish; the work budget caps it.
    // (Measured on the practice set: the mid tier needs up to ~900
    // nodes in its root subtree, the hard tier ~30,000.)
    const attempts = [
      { nodeCap: 8000, branchLimit: 1600 },
      { nodeCap: 200000, branchLimit: 100000 },
    ];
    for (const att of attempts) {
      this.nodesUsed = 0;
      this.branchNodeLimit = att.branchLimit;
      this.work.aborted = false;
      const grid = new Int8Array(this.W * this.H).fill(UNKNOWN);
      const r = this.search(grid, null, att.nodeCap);
      if (r.status === 'solved') return r.grid;
      if (r.status === 'work' || r.status === 'none') break;
      if (this.work.aborted) break;
    }
    // Best effort: propagate once more from scratch and fill the rest
    // empty, so the answer is always in the stated format. Give that
    // single propagation its own small allowance beyond the search budget.
    const partial = new Int8Array(this.W * this.H).fill(UNKNOWN);
    this.work.aborted = false;
    this.work.budget = Math.min(this.work.globalBudget, this.work.used + 10000);
    this.propagate(partial);
    for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
    return partial;
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n').map((l) => l.trim());
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const readClue = (line) => (line === '0' ? [] : line.split(/\s+/).map(Number));
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(readClue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(readClue(lines[1 + height + c]));
  return { width, height, rowClues, colClues };
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const work = { used: 0, budget: WORK_BUDGET, globalBudget: WORK_BUDGET, aborted: false };
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    let text;
    try {
      text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    // This puzzle's allowance: at most PER_PUZZLE_BUDGET fresh work, and
    // never past the global budget, so a hard puzzle cannot starve the rest.
    work.aborted = false;
    work.budget = Math.min(work.globalBudget, work.used + PER_PUZZLE_BUDGET);
    const { width, height, rowClues, colClues } = parsePuzzle(text);
    const puzzle = new Puzzle(width, height, rowClues, colClues, work);
    const grid = puzzle.solve();
    const rows = [];
    for (let r = 0; r < height; r++) {
      let row = '';
      for (let c = 0; c < width; c++) row += grid[r * width + c] === FILLED ? '#' : '.';
      rows.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
