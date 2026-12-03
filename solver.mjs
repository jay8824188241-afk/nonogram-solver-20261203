// Nonogram solver for make.fun's nonogram-solver-01 bounty.
//
// Approach (all deterministic: budgets are counted in line solves / moves,
// never in wall time, and every random choice comes from a seeded PRNG):
//   1. Exact line solving. Each row/column is a small automaton (block index
//      x current run length). A forward/backward DP over that automaton gives
//      the cells every completion agrees on; a counting variant also gives
//      the number of completions (log scale) and a fill probability
//      (marginal) per cell.
//   2. Constraint propagation to a fixed point with a dirty-line worklist.
//   3. Probing: try each unknown cell both ways under propagation; a value
//      that contradicts is ruled out, cells both trials agree on are fixed.
//   4. Depth-first search: branch over the placements of the most
//      constrained line when it has few completions, else on its most
//      uncertain cell (value order from combined row/column marginals),
//      with Luby restarts and seeded tie-breaking.
//   5. A min-conflicts local search over per-line min-flip costs, with
//      exact single-flip deltas and whole-line replacement moves, as a
//      finisher for instances where propagation stays weak.

const UNK = 0;
const FIL = 1;
const EMP = 2;

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32), hashing, Luby sequence.
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashText(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

// ---------------------------------------------------------------------------
// Puzzle parsing and verification.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const W = head[0];
  const H = head[1];
  const clue = (l) => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function clueOfLine(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FIL) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(p, grid) {
  const { W, H, rows, cols } = p;
  const tmp = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) tmp[x] = grid[y * W + x];
    if (!sameClue(clueOfLine(tmp.subarray(0, W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) tmp[y] = grid[y * W + x];
    if (!sameClue(clueOfLine(tmp.subarray(0, H)), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Line automaton.
//
// States: (j, r) for block j with r cells of it already placed
// (0 <= r <= clue[j]), plus one terminal state "all blocks placed".
//   empty transition: (j,0)->(j,0); (j,clue[j])->(j+1,0) or terminal;
//                     terminal->terminal; mid-block -> none.
//   filled transition: (j,r)->(j,r+1) for r < clue[j]; else none.
// Accepting states after the last cell: terminal, and (k-1, clue[k-1]).
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  const k = clue.length;
  const base = new Int32Array(k + 1);
  let S = 0;
  for (let j = 0; j < k; j++) {
    base[j] = S;
    S += clue[j] + 1;
  }
  const TERM = S;
  S += 1;
  const emptyNext = new Int32Array(S).fill(-1);
  const fillNext = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let r = 0; r <= len; r++) {
      const s = base[j] + r;
      if (r === 0) emptyNext[s] = s;
      if (r === len) emptyNext[s] = j + 1 < k ? base[j + 1] : TERM;
      if (r < len) fillNext[s] = s + 1;
    }
  }
  emptyNext[TERM] = TERM;
  accept[TERM] = 1;
  if (k > 0) accept[base[k - 1] + clue[k - 1]] = 1;
  const start = k > 0 ? base[0] : TERM;
  // Predecessor lists for sampling / backward walks.
  const predE = Array.from({ length: S }, () => []);
  const predF = Array.from({ length: S }, () => []);
  for (let s = 0; s < S; s++) {
    if (emptyNext[s] >= 0) predE[emptyNext[s]].push(s);
    if (fillNext[s] >= 0) predF[fillNext[s]].push(s);
  }
  return { k, S, TERM, start, emptyNext, fillNext, accept, predE, predF };
}

// Scratch buffers shared by the line DPs.
let dpCap = 0;
let Fb, Bb, Fc, Bc, actA, actB, inAct, rowActive;
function ensureDp(n, S) {
  const need = (n + 1) * S;
  if (need > dpCap) {
    dpCap = need;
    Fb = new Uint8Array(dpCap);
    Bb = new Uint8Array(dpCap);
    Fc = new Float64Array(dpCap);
    Bc = new Float64Array(dpCap);
    actA = new Int32Array(S * 2 + 16);
    actB = new Int32Array(S * 2 + 16);
    inAct = new Uint8Array(S);
    rowActive = new Int32Array((n + 1) * (S + 1) + 16);
  }
}

// Boolean forward/backward feasibility. Fills Fb/Bb rows 0..n.
// Returns true iff some completion exists.
function lineFeasible(cells, auto) {
  const n = cells.length;
  const { S, start, emptyNext, fillNext, accept } = auto;
  ensureDp(n, S);
  Fb.fill(0, 0, (n + 1) * S);
  Bb.fill(0, 0, (n + 1) * S);
  Fb[start] = 1;
  let cur = actA;
  let nxt = actB;
  let curN = 1;
  cur[0] = start;
  rowActive[0] = 1;
  rowActive[1] = start;
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const row = t * S;
    const nrow = (t + 1) * S;
    let nxtN = 0;
    inAct.fill(0, 0, S);
    for (let i = 0; i < curN; i++) {
      const s = cur[i];
      if (!Fb[row + s]) continue;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0 && !Fb[nrow + ns]) {
          Fb[nrow + ns] = 1;
          if (!inAct[ns]) { inAct[ns] = 1; nxt[nxtN++] = ns; }
        }
      }
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0 && !Fb[nrow + ns]) {
          Fb[nrow + ns] = 1;
          if (!inAct[ns]) { inAct[ns] = 1; nxt[nxtN++] = ns; }
        }
      }
    }
    if (nxtN === 0) return false;
    const base = (t + 1) * (S + 1);
    rowActive[base] = nxtN;
    for (let i = 0; i < nxtN; i++) rowActive[base + 1 + i] = nxt[i];
    const tmp = cur; cur = nxt; nxt = tmp;
    curN = nxtN;
  }
  let anyAcc = false;
  for (let i = 0; i < curN; i++) {
    const s = cur[i];
    if (accept[s]) {
      Bb[n * S + s] = 1;
      anyAcc = true;
    }
  }
  if (!anyAcc) return false;
  // Backward pass over forward-reachable states only.
  for (let t = n - 1; t >= 0; t--) {
    const c = cells[t];
    const row = t * S;
    const nrow = (t + 1) * S;
    const base = t * (S + 1);
    const cnt = rowActive[base];
    for (let i = 0; i < cnt; i++) {
      const s = rowActive[base + 1 + i];
      let ok = false;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0 && Bb[nrow + ns]) ok = true;
      }
      if (!ok && c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0 && Bb[nrow + ns]) ok = true;
      }
      if (ok) Bb[row + s] = 1;
    }
  }
  return true;
}

// Exact line solve (boolean): writes forced values into out.
// Returns false on contradiction.
function solveLineBool(cells, auto, out) {
  const n = cells.length;
  const { S, emptyNext, fillNext } = auto;
  if (!lineFeasible(cells, auto)) return false;
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const nrow = (t + 1) * S;
    const base = t * (S + 1);
    const cnt = rowActive[base];
    let canF = false;
    let canE = false;
    for (let i = 0; i < cnt; i++) {
      const s = rowActive[base + 1 + i];
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0 && Bb[nrow + ns]) canF = true;
      }
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0 && Bb[nrow + ns]) canE = true;
      }
      if (canF && canE) break;
    }
    if (!canF && !canE) return false;
    out[t] = canF && canE ? UNK : canF ? FIL : EMP;
  }
  return true;
}

// Counting line DP: marginals + log number of completions.
// Optional per-position prior weights (wF, wE) apply to UNK cells only
// (belief propagation); null weights = uniform counting.
// Writes marg[t] = P(filled). Returns log total weight, or -Infinity.
function lineCounts(cells, auto, marg, wF = null, wE = null) {
  const n = cells.length;
  const { S, start, emptyNext, fillNext, accept } = auto;
  ensureDp(n, S);
  Fc.fill(0, 0, (n + 1) * S);
  Bc.fill(0, 0, (n + 1) * S);
  Fc[start] = 1;
  let logScale = 0;
  // Forward pass over active states only.
  let cur = actA;
  let nxt = actB;
  let curN = 1;
  cur[0] = start;
  rowActive[0] = 1;
  rowActive[1] = start;
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const row = t * S;
    const nrow = (t + 1) * S;
    const wf = wF && c === UNK ? wF[t] : 1;
    const we = wE && c === UNK ? wE[t] : 1;
    let nxtN = 0;
    inAct.fill(0, 0, S);
    for (let i = 0; i < curN; i++) {
      const s = cur[i];
      const w = Fc[row + s];
      if (w === 0) continue;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0) {
          if (Fc[nrow + ns] === 0 && !inAct[ns]) { inAct[ns] = 1; nxt[nxtN++] = ns; }
          Fc[nrow + ns] += w * we;
        }
      }
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0) {
          if (Fc[nrow + ns] === 0 && !inAct[ns]) { inAct[ns] = 1; nxt[nxtN++] = ns; }
          Fc[nrow + ns] += w * wf;
        }
      }
    }
    if (nxtN === 0) return -Infinity;
    let mx = 0;
    for (let i = 0; i < nxtN; i++) {
      const v = Fc[nrow + nxt[i]];
      if (v > mx) mx = v;
    }
    if (mx === 0) return -Infinity;
    if (mx !== 1) {
      logScale += Math.log(mx);
      for (let i = 0; i < nxtN; i++) Fc[nrow + nxt[i]] /= mx;
    }
    const base = (t + 1) * (S + 1);
    rowActive[base] = nxtN;
    for (let i = 0; i < nxtN; i++) rowActive[base + 1 + i] = nxt[i];
    const tmp = cur; cur = nxt; nxt = tmp;
    curN = nxtN;
  }
  let accF = 0;
  for (let i = 0; i < curN; i++) {
    const s = cur[i];
    if (accept[s]) {
      accF += Fc[n * S + s];
      Bc[n * S + s] = 1;
    }
  }
  if (accF === 0) return -Infinity;
  const logComp = logScale + Math.log(accF);
  // Backward pass: only states forward-reachable at each row can matter.
  for (let t = n - 1; t >= 0; t--) {
    const c = cells[t];
    const row = t * S;
    const nrow = (t + 1) * S;
    const wf = wF && c === UNK ? wF[t] : 1;
    const we = wE && c === UNK ? wE[t] : 1;
    const base = t * (S + 1);
    const cnt = rowActive[base];
    let mx = 0;
    for (let i = 0; i < cnt; i++) {
      const s = rowActive[base + 1 + i];
      let w = 0;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0) w += we * Bc[nrow + ns];
      }
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0) w += wf * Bc[nrow + ns];
      }
      Bc[row + s] = w;
      if (w > mx) mx = w;
    }
    if (mx > 0 && mx !== 1) {
      for (let i = 0; i < cnt; i++) Bc[row + rowActive[base + 1 + i]] /= mx;
    }
  }
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const row = t * S;
    const nrow = (t + 1) * S;
    const wf = wF && c === UNK ? wF[t] : 1;
    const we = wE && c === UNK ? wE[t] : 1;
    const base = t * (S + 1);
    const cnt = rowActive[base];
    let sF = 0;
    let sE = 0;
    for (let i = 0; i < cnt; i++) {
      const s = rowActive[base + 1 + i];
      const w = Fc[row + s];
      if (w === 0) continue;
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0) sF += w * wf * Bc[nrow + ns];
      }
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0) sE += w * we * Bc[nrow + ns];
      }
    }
    const tot = sF + sE;
    marg[t] = tot > 0 ? sF / tot : c === FIL ? 1 : c === EMP ? 0 : 0.5;
  }
  return logComp;
}

// Enumerate completions of a line (patterns consistent with cells + clue),
// at most `cap`. Returns array of Int8Array patterns, or null if the count
// would exceed cap. Assumes feasibility was checked (Fb/Bb current for this
// line — call lineFeasible first; enumeration reuses those tables).
function enumeratePlacements(cells, auto, cap) {
  const n = cells.length;
  const { S, start, emptyNext, fillNext } = auto;
  const out = [];
  const pat = new Int8Array(n);
  let overflow = false;
  const rec = (t, s) => {
    if (overflow) return;
    if (t === n) {
      out.push(pat.slice());
      if (out.length > cap) overflow = true;
      return;
    }
    const c = cells[t];
    const nrow = (t + 1) * S;
    // Try filled first, then empty (order refined by caller scoring).
    if (c !== EMP) {
      const ns = fillNext[s];
      if (ns >= 0 && Bb[nrow + ns]) {
        pat[t] = FIL;
        rec(t + 1, ns);
      }
    }
    if (c !== FIL) {
      const ns = emptyNext[s];
      if (ns >= 0 && Bb[nrow + ns]) {
        pat[t] = EMP;
        rec(t + 1, ns);
      }
    }
  };
  rec(0, start);
  return overflow ? null : out;
}

// Most likely completion of a line under per-position fill priors
// (max-product DP). prior[t] = P(filled) for position t.
function bestPlacement(cells, auto, prior) {
  const n = cells.length;
  const { S, start, emptyNext, fillNext, accept } = auto;
  const NEG = -1e18;
  const D = new Float64Array((n + 1) * S).fill(NEG);
  const par = new Int32Array((n + 1) * S).fill(-1);
  const parVal = new Int8Array((n + 1) * S);
  D[start] = 0;
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const p = Math.min(1 - 1e-6, Math.max(1e-6, prior[t]));
    const wF = Math.log(p);
    const wE = Math.log(1 - p);
    const row = t * S;
    const nrow = (t + 1) * S;
    for (let s = 0; s < S; s++) {
      const dv = D[row + s];
      if (dv <= NEG / 2) continue;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0 && dv + wE > D[nrow + ns]) {
          D[nrow + ns] = dv + wE;
          par[nrow + ns] = s;
          parVal[nrow + ns] = EMP;
        }
      }
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0 && dv + wF > D[nrow + ns]) {
          D[nrow + ns] = dv + wF;
          par[nrow + ns] = s;
          parVal[nrow + ns] = FIL;
        }
      }
    }
  }
  let endS = -1;
  let endV = NEG;
  for (let s = 0; s < S; s++) {
    if (accept[s] && D[n * S + s] > endV) {
      endV = D[n * S + s];
      endS = s;
    }
  }
  if (endS < 0) return null;
  const pat = new Int8Array(n);
  let s = endS;
  for (let t = n - 1; t >= 0; t--) {
    pat[t] = parVal[(t + 1) * S + s];
    s = par[(t + 1) * S + s];
  }
  return pat;
}

// Sample a completion of a line from its posterior under fill priors.
function samplePlacement(cells, auto, prior, rng) {
  const n = cells.length;
  const { S, start, emptyNext, fillNext, accept, predE, predF } = auto;
  ensureDp(n, S);
  Fc.fill(0, 0, (n + 1) * S);
  Fc[start] = 1;
  for (let t = 0; t < n; t++) {
    const c = cells[t];
    const p = Math.min(1 - 1e-6, Math.max(1e-6, prior[t]));
    const row = t * S;
    const nrow = (t + 1) * S;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      const w = Fc[row + s];
      if (w === 0) continue;
      if (c !== FIL) {
        const ns = emptyNext[s];
        if (ns >= 0) {
          Fc[nrow + ns] += w * (1 - p);
          if (Fc[nrow + ns] > mx) mx = Fc[nrow + ns];
        }
      }
      if (c !== EMP) {
        const ns = fillNext[s];
        if (ns >= 0) {
          Fc[nrow + ns] += w * p;
          if (Fc[nrow + ns] > mx) mx = Fc[nrow + ns];
        }
      }
    }
    if (mx === 0) return null;
    for (let s = 0; s < S; s++) Fc[nrow + s] /= mx;
  }
  // Pick an accepting end state proportional to its forward weight.
  let tot = 0;
  for (let s = 0; s < S; s++) if (accept[s]) tot += Fc[n * S + s];
  if (tot === 0) return null;
  let r = rng() * tot;
  let state = -1;
  for (let s = 0; s < S; s++) {
    if (!accept[s]) continue;
    r -= Fc[n * S + s];
    if (r <= 0) {
      state = s;
      break;
    }
  }
  if (state < 0) state = auto.TERM;
  const pat = new Int8Array(n);
  for (let t = n - 1; t >= 0; t--) {
    const c = cells[t];
    const p = Math.min(1 - 1e-6, Math.max(1e-6, prior[t]));
    const row = t * S;
    // Candidate predecessors: (state, value, weight).
    let totW = 0;
    const cands = [];
    if (c !== FIL) {
      for (const s of predE[state]) {
        const w = Fc[row + s] * (1 - p);
        if (w > 0) {
          cands.push([s, EMP, w]);
          totW += w;
        }
      }
    }
    if (c !== EMP) {
      for (const s of predF[state]) {
        const w = Fc[row + s] * p;
        if (w > 0) {
          cands.push([s, FIL, w]);
          totW += w;
        }
      }
    }
    if (cands.length === 0) return null;
    let rr = rng() * totW;
    let chosen = cands[cands.length - 1];
    for (const cd of cands) {
      rr -= cd[2];
      if (rr <= 0) {
        chosen = cd;
        break;
      }
    }
    pat[t] = chosen[1];
    state = chosen[0];
  }
  return pat;
}

// ---------------------------------------------------------------------------
// Solver for one puzzle. Lines 0..H-1 are rows, H..H+W-1 are columns.
// Statistics discipline: lineUnk is maintained by propagate(); marginals
// and logComp are (re)computed by refreshStats(grid) and are only valid
// for the grid they were computed on — callers refresh before use.
// ---------------------------------------------------------------------------
class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.W;
    this.H = p.H;
    this.N = p.W * p.H;
    this.nLines = p.H + p.W;
    this.autos = [];
    this.lineCells = [];
    for (let y = 0; y < p.H; y++) {
      this.autos.push(buildAutomaton(p.rows[y]));
      const idx = new Int32Array(p.W);
      for (let x = 0; x < p.W; x++) idx[x] = y * p.W + x;
      this.lineCells.push(idx);
    }
    for (let x = 0; x < p.W; x++) {
      this.autos.push(buildAutomaton(p.cols[x]));
      const idx = new Int32Array(p.H);
      for (let y = 0; y < p.H; y++) idx[y] = y * p.W + x;
      this.lineCells.push(idx);
    }
    this.lineUnk = new Int32Array(this.nLines);
    this.lineLogComp = new Float64Array(this.nLines);
    this.lineMarg = this.lineCells.map((idx) => new Float32Array(idx.length).fill(0.5));
    // Incremental statistics: lines whose cells changed since their
    // marginals were computed. During DFS a trail of saved statistics
    // lets backtracking restore ancestor values exactly.
    this.dirty = new Set();
    for (let l = 0; l < this.nLines; l++) this.dirty.add(l);
    this.trail = [];
    this.useTrail = false;
    // Nogood learning state (persists across restarts of one puzzle).
    this.nogoods = [];
    this.nogoodIndex = new Map();
    this.nogoodSeen = new Set();
    this.jumpTo = -1;
    this.conflictLine = -1;
    this.activity = new Float64Array(this.N);
    this.conflictCount = 0;
    this.branchMode = 'conf';
    this.work = 0;
    this.buf = new Int8Array(Math.max(p.W, p.H));
    this.out = new Int8Array(Math.max(p.W, p.H));
    this.inQ = new Uint8Array(this.nLines);
    this.queue = new Int32Array(this.nLines * 4 + 16);
    this.dfsOut = false;
  }

  perpLine(line, t) {
    return line < this.H ? this.H + t : t;
  }

  gather(line, grid) {
    const idx = this.lineCells[line];
    let unk = 0;
    for (let t = 0; t < idx.length; t++) {
      const v = grid[idx[t]];
      this.buf[t] = v;
      if (v === UNK) unk++;
    }
    return unk;
  }

  // Propagate to a fixed point (boolean line DP). seedLines null = all.
  // With a ctx, assignments are recorded (level / reason line / order)
  // for nogood learning. Returns 'solved' | 'stuck' | 'contradiction' |
  // 'budget'; on contradiction this.conflictLine names a conflicting line.
  propagate(grid, seedLines, budget, ctx = null) {
    let qh = 0;
    let qt = 0;
    const push = (l) => {
      if (!this.inQ[l]) {
        this.inQ[l] = 1;
        if (qt >= this.queue.length) {
          const nq = new Int32Array(this.queue.length * 2);
          nq.set(this.queue.subarray(qh, qt));
          qt -= qh;
          qh = 0;
          this.queue = nq;
        }
        this.queue[qt++] = l;
      }
    };
    if (seedLines === null) {
      for (let l = 0; l < this.nLines; l++) push(l);
    } else {
      for (const l of seedLines) push(l);
    }
    let used = 0;
    const drain = (status) => {
      while (qh < qt) this.inQ[this.queue[qh++]] = 0;
      this.work += used;
      return status;
    };
    while (qh < qt) {
      const l = this.queue[qh++];
      this.inQ[l] = 0;
      this.dirty.add(l);
      const idx = this.lineCells[l];
      const n = idx.length;
      const unk = this.gather(l, grid);
      this.lineUnk[l] = unk;
      if (unk === 0) {
        const clue = l < this.H ? this.p.rows[l] : this.p.cols[l - this.H];
        const cells = [];
        for (let t = 0; t < n; t++) cells.push(this.buf[t]);
        if (!sameClue(clueOfLine(cells), clue)) {
          this.conflictLine = l;
          return drain('contradiction');
        }
        continue;
      }
      if (++used > budget) return drain('budget');
      if (!solveLineBool(this.buf.subarray(0, n), this.autos[l], this.out)) {
        this.conflictLine = l;
        return drain('contradiction');
      }
      let newUnk = unk;
      for (let t = 0; t < n; t++) {
        const nv = this.out[t];
        if (nv !== UNK && nv !== this.buf[t]) {
          const cell = idx[t];
          grid[cell] = nv;
          if (ctx) {
            ctx.levels[cell] = ctx.depth;
            ctx.reasons[cell] = l;
            ctx.orders[cell] = ctx.counter.n++;
          }
          newUnk--;
          const pl = this.perpLine(l, t);
          push(pl);
          this.dirty.add(l);
          this.dirty.add(pl);
        }
      }
      this.lineUnk[l] = newUnk;
    }
    this.work += used;
    for (let i = 0; i < this.N; i++) if (grid[i] === UNK) return 'stuck';
    if (verifyGrid(this.p, grid)) return 'solved';
    // Full but wrong: name a violating line as the conflict.
    for (let l = 0; l < this.nLines; l++) {
      const idx = this.lineCells[l];
      const cells = [];
      for (let t = 0; t < idx.length; t++) cells.push(grid[idx[t]]);
      const clue = l < this.H ? this.p.rows[l] : this.p.cols[l - this.H];
      if (!sameClue(clueOfLine(cells), clue)) {
        this.conflictLine = l;
        break;
      }
    }
    return 'contradiction';
  }

  countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < this.N; i++) if (grid[i] === UNK) n++;
    return n;
  }

  // Recompute lineUnk for every line from the grid (cheap, no DP).
  recomputeLineUnk(grid) {
    for (let l = 0; l < this.nLines; l++) {
      const idx = this.lineCells[l];
      let unk = 0;
      for (let t = 0; t < idx.length; t++) if (grid[idx[t]] === UNK) unk++;
      this.lineUnk[l] = unk;
    }
  }

  // Counting DP for one line on the current grid: stores marginals +
  // logComp. Returns logComp. During DFS the overwritten statistics are
  // saved on the trail first.
  countLine(l, grid) {
    if (this.useTrail) {
      this.trail.push({
        line: l,
        marg: this.lineMarg[l].slice(),
        logComp: this.lineLogComp[l],
        unk: this.lineUnk[l],
      });
    }
    const idx = this.lineCells[l];
    const n = idx.length;
    const unk = this.gather(l, grid);
    this.lineUnk[l] = unk;
    if (unk === 0) {
      this.lineLogComp[l] = 0;
      return 0;
    }
    this.work++;
    const lc = lineCounts(this.buf.subarray(0, n), this.autos[l], this.lineMarg[l]);
    this.lineLogComp[l] = lc;
    return lc;
  }

  // Recompute statistics for dirty lines only.
  recount(grid) {
    if (this.dirty.size === 0) return;
    for (const l of this.dirty) this.countLine(l, grid);
    this.dirty.clear();
  }

  // Restore statistics saved on the trail down to `mark`.
  restoreTrail(mark) {
    while (this.trail.length > mark) {
      const e = this.trail.pop();
      this.lineMarg[e.line].set(e.marg);
      this.lineLogComp[e.line] = e.logComp;
      this.lineUnk[e.line] = e.unk;
    }
  }

  markCellDirty(cell) {
    this.dirty.add((cell / this.W) | 0);
    this.dirty.add(this.H + (cell % this.W));
  }

  markAllDirty() {
    for (let l = 0; l < this.nLines; l++) this.dirty.add(l);
  }

  // Full stats refresh (local-search setup, fallback).
  refreshStats(grid) {
    this.markAllDirty();
    this.recount(grid);
  }

  markAllStatsDirty() {
    this.markAllDirty();
  }

  cellProb(cell) {
    const x = cell % this.W;
    const y = (cell / this.W) | 0;
    const pr = this.lineMarg[y][x];
    const pc = this.lineMarg[this.H + x][y];
    const orr = pr / Math.max(1e-6, 1 - pr);
    const oc = pc / Math.max(1e-6, 1 - pc);
    const o = orr * oc;
    return o / (1 + o);
  }

  // Belief propagation: iteratively refine per-cell fill beliefs with
  // weighted line DPs (row beliefs feed column DPs and vice versa).
  // b: Float64Array(N) in/out. Returns b.
  beliefPropagate(grid, b, rounds) {
    const mr = this.bpMr ?? (this.bpMr = new Float64Array(this.N));
    const mc = this.bpMc ?? (this.bpMc = new Float64Array(this.N));
    const margTmp = new Float32Array(Math.max(this.W, this.H));
    const wF = new Float64Array(Math.max(this.W, this.H));
    const wE = new Float64Array(Math.max(this.W, this.H));
    for (let i = 0; i < this.N; i++) {
      if (grid[i] === FIL) b[i] = 1;
      else if (grid[i] === EMP) b[i] = 0;
      else if (!(b[i] > 0 && b[i] < 1)) b[i] = 0.5;
    }
    const odds = (p) => {
      const c = Math.min(1 - 1e-6, Math.max(1e-6, p));
      return c / (1 - c);
    };
    for (let r = 0; r < rounds; r++) {
      for (let l = 0; l < this.nLines; l++) {
        const idx = this.lineCells[l];
        const n = idx.length;
        this.gather(l, grid);
        for (let t = 0; t < n; t++) {
          wF[t] = b[idx[t]];
          wE[t] = 1 - b[idx[t]];
        }
        this.work++;
        lineCounts(this.buf.subarray(0, n), this.autos[l], margTmp, wF, wE);
        const dst = l < this.H ? mr : mc;
        for (let t = 0; t < n; t++) dst[idx[t]] = margTmp[t];
      }
      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== UNK) continue;
        const oNew = (odds(mr[i]) * odds(mc[i])) / odds(b[i]);
        const oDamped = Math.sqrt(odds(b[i]) * oNew);
        b[i] = Math.min(1 - 1e-4, Math.max(1e-4, oDamped / (1 + oDamped)));
      }
    }
    return b;
  }

  // BP-guided decimation: fix the most confident cells, propagate, repeat.
  // Fixes are guesses; on contradiction the caller discards this grid.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  bpDecimate(grid, budget) {
    const startWork = this.work;
    let st = this.propagate(grid, null, budget);
    if (st !== 'stuck') return st;
    const b = new Float64Array(this.N).fill(0.5);
    for (let round = 0; round < 60; round++) {
      if (this.work - startWork > budget) return 'budget';
      this.beliefPropagate(grid, b, 6);
      const cands = [];
      for (let i = 0; i < this.N; i++) {
        if (grid[i] === UNK) cands.push([Math.abs(b[i] - 0.5), i]);
      }
      if (cands.length === 0) {
        return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
      }
      cands.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
      const topConf = cands[0][0];
      if (topConf < 0.32) return 'stuck';
      const seeds = [];
      let fixed = 0;
      for (const [conf, cell] of cands) {
        if (conf >= 0.49 || (fixed === 0 && conf >= 0.32)) {
          grid[cell] = b[cell] >= 0.5 ? FIL : EMP;
          seeds.push((cell / this.W) | 0, this.H + (cell % this.W));
          fixed++;
          if (fixed >= 40) break;
        } else break;
      }
      if (fixed === 0) return 'stuck';
      st = this.propagate(grid, seeds, budget - (this.work - startWork));
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // Probing (singleton consistency w.r.t. propagation). Mutates grid.
  // maxCands caps how many candidate cells each round tries (selective
  // probing for large grids). With a ctx, contradicting trials also
  // learn nogoods.
  probe(grid, budget, trialCap, maxCands = Infinity, ctx = null, maxRounds = Infinity) {
    const startWork = this.work;
    let st = this.propagate(grid, null, budget);
    if (st !== 'stuck') return st;
    let moved = true;
    let rounds = 0;
    while (moved && rounds++ < maxRounds) {
      moved = false;
      if (this.work - startWork > budget) return 'budget';
      this.recount(grid);
      const cands = [];
      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== UNK) continue;
        const x = i % this.W;
        const y = (i / this.W) | 0;
        const m = Math.min(this.lineUnk[y], this.lineUnk[this.H + x]);
        const pr = this.cellProb(i);
        cands.push([m, -Math.abs(pr - 0.5), i]);
      }
      cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      if (cands.length > maxCands) cands.length = maxCands;
      for (const [, , cell] of cands) {
        if (grid[cell] !== UNK) continue;
        if (this.work - startWork > budget) return 'budget';
        const y = (cell / this.W) | 0;
        const x = cell % this.W;
        const savedDirty = new Set(this.dirty);
        const savedUnk = this.lineUnk.slice();
        const trials = [];
        for (const v of [FIL, EMP]) {
          const g = grid.slice();
          g[cell] = v;
          const s = this.propagate(g, [y, this.H + x], trialCap);
          trials.push({ g, s, ctxT: null, nogoodId: -1, v });
          if (s === 'solved') {
            grid.set(g);
            return 'solved';
          }
        }
        this.dirty = savedDirty;
        this.lineUnk.set(savedUnk);
        // Lazily re-run trials with assignment recording only when the
        // outcome feeds learning or adoption.
        if (ctx) {
          const [ta, tb] = trials;
          let needCtx = ta.s === 'contradiction' || tb.s === 'contradiction';
          if (!needCtx && ta.s === 'stuck' && tb.s === 'stuck') {
            for (let i = 0; i < this.N; i++) {
              if (grid[i] === UNK && ta.g[i] !== UNK && ta.g[i] === tb.g[i]) {
                needCtx = true;
                break;
              }
            }
          }
          if (needCtx) {
            for (const tr of trials) {
              if (tr.s === 'budget') continue;
              const ctxT = {
                levels: ctx.levels.slice(),
                reasons: ctx.reasons.slice(),
                orders: ctx.orders.slice(),
                counter: { n: ctx.counter.n },
                decisions: ctx.decisions,
                depth: ctx.depth,
              };
              ctxT.levels[cell] = ctx.depth;
              ctxT.reasons[cell] = -1;
              ctxT.orders[cell] = ctxT.counter.n++;
              const g2 = grid.slice();
              g2[cell] = tr.v;
              this.propagate(g2, [y, this.H + x], trialCap, ctxT);
              tr.ctxT = ctxT;
              if (tr.s === 'contradiction') tr.nogoodId = this.analyzeConflict(g2, ctxT).nogoodId;
            }
            this.dirty = savedDirty;
            this.lineUnk.set(savedUnk);
          }
        }
        const [a, b] = trials;
        if (a.s === 'contradiction' && b.s === 'contradiction') return 'contradiction';
        if (a.s === 'contradiction' || b.s === 'contradiction') {
          const keep = a.s === 'contradiction' ? b : a;
          const bad = a.s === 'contradiction' ? a : b;
          if (keep.s === 'budget') continue;
          for (let i = 0; i < this.N; i++) {
            if (grid[i] !== keep.g[i]) {
              this.markCellDirty(i);
              if (ctx && keep.ctxT) {
                ctx.levels[i] = keep.ctxT.levels[i];
                ctx.reasons[i] = keep.ctxT.reasons[i];
                ctx.orders[i] = keep.ctxT.orders[i];
              }
            }
          }
          grid.set(keep.g);
          if (ctx) {
            if (keep.ctxT) ctx.counter.n = Math.max(ctx.counter.n, keep.ctxT.counter.n);
            ctx.levels[cell] = ctx.depth;
            ctx.reasons[cell] = bad.nogoodId >= 0 ? -4 - bad.nogoodId : -3;
            ctx.orders[cell] = ctx.counter.n++;
          }
          moved = true;
          const s2 = this.propagate(grid, null, budget - (this.work - startWork));
          if (s2 !== 'stuck') return s2;
          continue;
        }
        if (a.s === 'budget' || b.s === 'budget') continue;
        let changed = false;
        for (let i = 0; i < this.N; i++) {
          if (grid[i] === UNK && a.g[i] !== UNK && a.g[i] === b.g[i]) {
            grid[i] = a.g[i];
            this.markCellDirty(i);
            changed = true;
            if (ctx && a.ctxT && b.ctxT) {
              const setA = new Set();
              this.expandLiteral(this.litCode(i, a.g[i]), a.g, a.ctxT, setA, false);
              setA.delete(this.litCode(cell, FIL));
              const setB = new Set();
              this.expandLiteral(this.litCode(i, b.g[i]), b.g, b.ctxT, setB, false);
              setB.delete(this.litCode(cell, EMP));
              const codes = [...setA, ...setB, this.litCode(i, a.g[i] === FIL ? EMP : FIL)];
              const id = this.learnNogoodCodes(codes);
              ctx.levels[i] = ctx.depth;
              ctx.reasons[i] = id >= 0 ? -4 - id : -3;
              ctx.orders[i] = ctx.counter.n++;
            }
          }
        }
        if (changed) {
          moved = true;
          const s2 = this.propagate(grid, null, budget - (this.work - startWork));
          if (s2 !== 'stuck') return s2;
        }
      }
    }
    return 'stuck';
  }

  // Most constrained line by completion count, among the lines with the
  // fewest unknowns. Returns {line, logComp} or null.
  pickLine(grid) {
    const cand = [];
    for (let l = 0; l < this.nLines; l++) {
      if (this.lineUnk[l] > 0) cand.push(l);
    }
    if (cand.length === 0) return null;
    cand.sort((a, b) => this.lineUnk[a] - this.lineUnk[b] || a - b);
    let line = -1;
    let bestLc = Infinity;
    for (const l of cand.slice(0, 10)) {
      const lc = this.countLine(l, grid);
      if (lc < bestLc) {
        bestLc = lc;
        line = l;
      }
    }
    return { line, logComp: bestLc };
  }

  // Prior P(filled) per position of a line, from the perpendicular BP
  // beliefs (column beliefs for a row, row beliefs for a column).
  linePrior(line) {
    const idx = this.lineCells[line];
    const src = line < this.H ? this.bpMc : this.bpMr;
    const prior = new Float64Array(idx.length);
    for (let t = 0; t < idx.length; t++) prior[t] = src ? src[idx[t]] : 0.5;
    return prior;
  }

  patternAssigns(line, pat) {
    const idx = this.lineCells[line];
    const assigns = [];
    for (let t = 0; t < idx.length; t++) {
      if (this.buf[t] === UNK) assigns.push([idx[t], pat[t]]);
    }
    return assigns;
  }

  // Exact placement options for a tight line, best-first by the exact
  // perpendicular marginals. Returns {options, complete} or null.
  exactPlacements(line, grid, cap = 1200, topK = 16) {
    const idx = this.lineCells[line];
    const n = idx.length;
    this.gather(line, grid);
    if (!lineFeasible(this.buf.subarray(0, n), this.autos[line])) return null;
    const pats = enumeratePlacements(this.buf.subarray(0, n), this.autos[line], cap);
    if (!pats || pats.length <= 1) return null;
    const scored = pats.map((pat) => {
      let score = 0;
      for (let t = 0; t < n; t++) {
        if (this.buf[t] !== UNK) continue;
        const cell = idx[t];
        const perp = this.perpLine(line, t);
        const pt = line < this.H ? ((cell / this.W) | 0) : cell % this.W;
        const pm = this.lineMarg[perp][pt];
        const p = Math.min(0.999, Math.max(0.001, pm));
        score += pat[t] === FIL ? Math.log(p) : Math.log(1 - p);
      }
      return [score, pat];
    });
    scored.sort((a, b) => b[0] - a[0]);
    const complete = scored.length <= topK;
    return {
      options: scored.slice(0, topK).map(([, pat]) => this.patternAssigns(line, pat)),
      complete,
    };
  }

  // Placement probing on the tightest line: try every placement under
  // propagation, eliminate contradicting ones, fix cells all surviving
  // trials agree on. Returns 'solved' | 'stuck' | 'contradiction' |
  // 'budget' | 'skip' (no tight line). Mutates grid.
  probePlacements(grid, budget, ctx = null) {
    const startWork = this.work;
    let anyChanged = false;
    for (let round = 0; round < 4; round++) {
      const st = this.probePlacementsOnce(grid, budget - (this.work - startWork), ctx);
      if (st === 'solved' || st === 'contradiction') return st;
      if (st === 'skip' || st === 'budget') return anyChanged ? 'stuck' : st;
      if (st === 'changed') {
        anyChanged = true;
        continue;
      }
      return 'stuck';
    }
    return 'stuck';
  }

  probePlacementsOnce(grid, budget, ctx = null) {
    const startWork = this.work;
    const picked = this.pickLine(grid);
    if (!picked) return 'skip';
    const { line, logComp: bestLc } = picked;
    if (bestLc >= Math.log(300)) return 'skip';
    const idx = this.lineCells[line];
    const n = idx.length;
    this.gather(line, grid);
    if (!lineFeasible(this.buf.subarray(0, n), this.autos[line])) return 'contradiction';
    const pats = enumeratePlacements(this.buf.subarray(0, n), this.autos[line], 300);
    if (!pats || pats.length <= 1) return 'skip';
    const cellsSnapshot = this.buf.slice(0, n);
    const savedDirty = new Set(this.dirty);
    const savedUnk = this.lineUnk.slice();
    let inter = null;
    let survivors = 0;
    for (const pat of pats) {
      if (this.work - startWork > budget) {
        this.dirty = savedDirty;
        this.lineUnk.set(savedUnk);
        return 'budget';
      }
      const g = grid.slice();
      const seeds = [];
      let ctxT = null;
      if (ctx) {
        ctxT = {
          levels: ctx.levels.slice(),
          reasons: ctx.reasons.slice(),
          orders: ctx.orders.slice(),
          counter: { n: ctx.counter.n },
          decisions: ctx.decisions,
          depth: ctx.depth,
        };
      }
      for (let t = 0; t < n; t++) {
        if (cellsSnapshot[t] === UNK) {
          g[idx[t]] = pat[t];
          seeds.push((idx[t] / this.W) | 0, this.H + (idx[t] % this.W));
          if (ctxT) {
            ctxT.levels[idx[t]] = ctx.depth;
            ctxT.reasons[idx[t]] = -1;
            ctxT.orders[idx[t]] = ctxT.counter.n++;
          }
        }
      }
      const st = this.propagate(g, seeds, 20000, ctxT);
      if (st === 'contradiction' && ctxT) this.analyzeConflict(g, ctxT);
      if (st === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (st === 'contradiction') continue;
      if (st === 'budget') continue;
      survivors++;
      if (inter === null) {
        inter = g;
      } else {
        for (let i = 0; i < this.N; i++) {
          if (inter[i] !== g[i]) inter[i] = UNK;
        }
      }
    }
    this.dirty = savedDirty;
    this.lineUnk.set(savedUnk);
    if (survivors === 0) return 'contradiction';
    let changed = false;
    for (let i = 0; i < this.N; i++) {
      if (grid[i] === UNK && inter[i] !== UNK) {
        grid[i] = inter[i];
        this.markCellDirty(i);
        changed = true;
      }
    }
    if (!changed) return 'stuck';
    const st = this.propagate(grid, null, budget - (this.work - startWork));
    if (st === 'budget') return 'stuck';
    if (st === 'stuck') return 'changed';
    return st;
  }

  // Belief-guided placement options for a loose line: the most likely
  // placement plus distinct posterior samples.
  sampledPlacements(line, grid, rng, K) {
    const idx = this.lineCells[line];
    const n = idx.length;
    this.gather(line, grid);
    const cells = this.buf.slice(0, n);
    const prior = this.linePrior(line);
    const pats = [];
    const seen = new Set();
    const keyOf = (pat) => {
      let s = '';
      for (let t = 0; t < n; t++) if (cells[t] === UNK) s += pat[t] === FIL ? '1' : '0';
      return s;
    };
    const best = bestPlacement(cells, this.autos[line], prior);
    if (best) {
      pats.push(best);
      seen.add(keyOf(best));
    }
    this.work += 2;
    let tries = 0;
    while (pats.length < K && tries < K * 5) {
      tries++;
      const s = samplePlacement(cells, this.autos[line], prior, rng);
      this.work++;
      if (!s) break;
      const k = keyOf(s);
      if (!seen.has(k)) {
        seen.add(k);
        pats.push(s);
      }
    }
    if (pats.length === 0) return null;
    const scored = pats.map((pat) => {
      let score = 0;
      for (let t = 0; t < n; t++) {
        if (cells[t] !== UNK) continue;
        const p = Math.min(0.999, Math.max(0.001, prior[t]));
        score += pat[t] === FIL ? Math.log(p) : Math.log(1 - p);
      }
      return [score, pat];
    });
    scored.sort((a, b) => b[0] - a[0]);
    this.buf.set(cells);
    return scored.map(([, pat]) => this.patternAssigns(line, pat));
  }

  litCode(cell, value) {
    return cell * 2 + (value === FIL ? 1 : 0);
  }

  // Minimal subset of a line's assigned cells (with order < maxOrder)
  // that still forces targetCell to targetValue, or still makes the
  // line infeasible when targetCell < 0. QuickXplain minimization with
  // DP tests, cached by candidate signature.
  minimizeLineReason(line, grid, ctx, targetCell, targetValue, maxOrder) {
    const idx = this.lineCells[line];
    const n = idx.length;
    const auto = this.autos[line];
    let targetPos = -1;
    const cand = [];
    for (let t = 0; t < n; t++) {
      const cell = idx[t];
      if (cell === targetCell) {
        targetPos = t;
        continue;
      }
      if (grid[cell] !== UNK && ctx.orders[cell] < maxOrder) cand.push(t);
    }
    const toLits = (set) => set.map((t) => this.litCode(idx[t], grid[idx[t]]));
    if (cand.length === 0) return [];
    const cacheKey =
      line + ':' + targetCell + ':' + targetValue + ':' +
      cand.map((t) => t + '=' + grid[idx[t]]).join('.');
    if (!this.minCache) this.minCache = new Map();
    const cached = this.minCache.get(cacheKey);
    if (cached) return toLits(cached);
    const cells = new Int8Array(n);
    const out = new Int8Array(n);
    const test = (set) => {
      this.work++;
      cells.fill(UNK);
      for (const t of set) cells[t] = grid[idx[t]];
      if (targetCell < 0) return !lineFeasible(cells, auto);
      if (!solveLineBool(cells, auto, out)) return false;
      return out[targetPos] === targetValue;
    };
    if (!test(cand)) return toLits(cand);
    const qx = (S, B) => {
      if (S.length === 0 || test(B)) return [];
      if (S.length === 1) return S.slice();
      const mid = S.length >> 1;
      const S1 = S.slice(0, mid);
      const S2 = S.slice(mid);
      const d1 = qx(S2, B.concat(S1));
      const d2 = qx(S1, B.concat(d1));
      return d1.concat(d2);
    };
    const set = qx(cand, []);
    if (this.minCache.size > 8000) this.minCache.clear();
    this.minCache.set(cacheKey, set);
    return toLits(set);
  }

  // Expand one literal to the decision literals that entail it.
  expandLiteral(code, grid, ctx, out, minimize = true) {
    const stack = [code];
    let guard = 0;
    while (stack.length > 0 && guard++ < 3000) {
      const cur = stack.pop();
      const cell = (cur / 2) | 0;
      const reason = ctx.reasons[cell];
      if (reason === -1) {
        if (ctx.levels[cell] >= 1) out.add(cur);
        continue;
      }
      if (reason >= 0) {
        if (minimize) {
          const lits = this.minimizeLineReason(reason, grid, ctx, cell, grid[cell], ctx.orders[cell]);
          for (const l of lits) stack.push(l);
        } else {
          const ridx = this.lineCells[reason];
          const ord = ctx.orders[cell];
          for (let t = 0; t < ridx.length; t++) {
            const c2 = ridx[t];
            if (c2 !== cell && grid[c2] !== UNK && ctx.orders[c2] < ord) {
              stack.push(this.litCode(c2, grid[c2]));
            }
          }
        }
        continue;
      }
      if (reason <= -4) {
        const ng = this.nogoods[-4 - reason];
        if (ng) {
          for (const l of ng) if (((l / 2) | 0) !== cell) stack.push(l);
        }
        continue;
      }
      // Probe-derived fallback: decisions up to its level.
      const lvl = ctx.levels[cell];
      for (let c2 = 0; c2 < this.N; c2++) {
        if (ctx.reasons[c2] === -1 && ctx.levels[c2] >= 1 && ctx.levels[c2] <= lvl) {
          out.add(this.litCode(c2, grid[c2]));
        }
      }
    }
  }

  learnNogoodCodes(codes) {
    if (codes.length === 0 || codes.length > 48) return -1;
    const sorted = [...codes].sort((a, b) => a - b);
    const key = sorted.join(',');
    if (this.nogoodSeen.has(key)) return -1;
    if (this.nogoods.length >= 40000) return -1;
    this.nogoodSeen.add(key);
    const id = this.nogoods.length;
    this.nogoods.push(Int32Array.from(sorted));
    for (const code of sorted) {
      let arr = this.nogoodIndex.get(code);
      if (!arr) {
        arr = [];
        this.nogoodIndex.set(code, arr);
      }
      arr.push(id);
    }
    return id;
  }

  // Conflict analysis with minimized reasons and 1UIP-style expansion:
  // expand current-level literals (highest order first) until one
  // remains, then expand the rest to decisions. Learns the nogood and
  // returns {jumpTo, nogoodId}.
  analyzeConflict(grid, ctx) {
    const line = this.conflictLine;
    if (line < 0) return { jumpTo: 0, nogoodId: -1 };
    const set = new Set();
    const idx = this.lineCells[line];
    const conflictLits = [];
    for (let t = 0; t < idx.length; t++) {
      const cell = idx[t];
      if (grid[cell] !== UNK) conflictLits.push(this.litCode(cell, grid[cell]));
    }
    // Minimize the conflict set itself first.
    const minConflict = this.minimizeLineReason(line, grid, ctx, -1, UNK, Infinity);
    for (const l of minConflict) set.add(l);
    if (set.size === 0) for (const l of conflictLits) set.add(l);
    let guard = 0;
    while (guard++ < 3000) {
      // Expand the highest-order expandable literal until only decision
      // literals remain (decision-only nogoods require full expansion).
      let target = -1;
      let targetOrd = -1;
      for (const code of set) {
        const cell = (code / 2) | 0;
        const reason = ctx.reasons[cell];
        const expandable = reason >= 0 || reason === -3 || reason <= -4;
        if (!expandable) continue;
        const ord = ctx.orders[cell];
        if (ord > targetOrd) {
          targetOrd = ord;
          target = code;
        }
      }
      if (target < 0) break;
      set.delete(target);
      const cell = (target / 2) | 0;
      const reason = ctx.reasons[cell];
      if (reason >= 0) {
        const lits = this.minimizeLineReason(reason, grid, ctx, cell, grid[cell], ctx.orders[cell]);
        for (const l of lits) set.add(l);
      } else if (reason <= -4) {
        const ng = this.nogoods[-4 - reason];
        if (ng) for (const l of ng) if (((l / 2) | 0) !== cell) set.add(l);
      } else {
        const lvl = ctx.levels[cell];
        for (let c2 = 0; c2 < this.N; c2++) {
          if (ctx.reasons[c2] === -1 && ctx.levels[c2] >= 1 && ctx.levels[c2] <= lvl) {
            set.add(this.litCode(c2, grid[c2]));
          }
        }
      }
      if (set.size > 600) break;
    }
    const codes = [];
    let maxLvl = 0;
    for (const code of set) {
      const cell = (code / 2) | 0;
      if (ctx.reasons[cell] === -1 && ctx.levels[cell] >= 1) {
        codes.push(code);
        if (ctx.levels[cell] > maxLvl) maxLvl = ctx.levels[cell];
      }
    }
    if (codes.length === 0) return { jumpTo: 0, nogoodId: -1 };
    this.lastCore = codes;
    const nogoodId = this.learnNogoodCodes(codes);
    // VSIDS activity: bump nogood cells and the conflict line's cells.
    for (const code of codes) this.activity[(code / 2) | 0] += 1;
    for (let t = 0; t < idx.length; t++) this.activity[idx[t]] += 0.5;
    if (++this.conflictCount % 200 === 0) {
      for (let i = 0; i < this.N; i++) this.activity[i] *= 0.9;
    }
    return { jumpTo: Math.max(0, maxLvl - 1), nogoodId };
  }

  // If a learned nogood is fully matched by the grid (checking nogoods
  // that mention a cell assigned at `depth`), return its backjump depth.
  nogoodCheck(grid, ctx, depth) {
    if (this.nogoods.length === 0) return -1;
    for (let cell = 0; cell < this.N; cell++) {
      if (ctx.levels[cell] !== depth || grid[cell] === UNK) continue;
      const ids = this.nogoodIndex.get(this.litCode(cell, grid[cell]));
      if (!ids) continue;
      for (const id of ids) {
        const ng = this.nogoods[id];
        let all = true;
        let maxLvl = 0;
        for (const code of ng) {
          const c2 = (code / 2) | 0;
          const v2 = code % 2 === 1 ? FIL : EMP;
          if (grid[c2] !== v2) {
            all = false;
            break;
          }
          if (ctx.levels[c2] > maxLvl) maxLvl = ctx.levels[c2];
        }
        if (all) return Math.max(0, maxLvl - 1);
      }
    }
    return -1;
  }

  // Record cells fixed by probing (sound deductions) into ctx, skipping
  // cells probing already recorded with precise reasons.
  recordProbeFixes(before, grid, ctx) {
    for (let i = 0; i < this.N; i++) {
      if (before[i] === UNK && grid[i] !== UNK && ctx.reasons[i] === -2) {
        ctx.levels[i] = ctx.depth;
        ctx.reasons[i] = -3;
        ctx.orders[i] = ctx.counter.n++;
      }
    }
  }

  // Nogood unit propagation: force cells from unit nogoods, propagate,
  // repeat. Returns 'ok' | 'solved' | 'contradiction' | 'budget'
  // (jumpTo set on contradiction).
  applyNogoods(grid, ctx, budget) {
    if (this.nogoods.length === 0) return 'ok';
    const startWork = this.work;
    let changed = true;
    while (changed) {
      changed = false;
      const seeds = [];
      for (let cell = 0; cell < this.N; cell++) {
        if (ctx.levels[cell] !== ctx.depth || grid[cell] === UNK) continue;
        const ids = this.nogoodIndex.get(this.litCode(cell, grid[cell]));
        if (!ids) continue;
        for (const id of ids) {
          const ng = this.nogoods[id];
          let unassigned = -1;
          let unassignedVal = UNK;
          let maxLvl = 0;
          let state = 'unit';
          for (const code of ng) {
            const c2 = (code / 2) | 0;
            const v2 = code % 2 === 1 ? FIL : EMP;
            if (grid[c2] === UNK) {
              if (unassigned >= 0) {
                state = 'open';
                break;
              }
              unassigned = c2;
              unassignedVal = v2;
            } else if (grid[c2] !== v2) {
              state = 'open';
              break;
            } else if (ctx.levels[c2] > maxLvl) {
              maxLvl = ctx.levels[c2];
            }
          }
          if (state === 'open') continue;
          if (unassigned < 0) {
            this.lastCore = ng.slice();
            this.jumpTo = Math.max(0, maxLvl - 1);
            return 'contradiction';
          }
          grid[unassigned] = unassignedVal === FIL ? EMP : FIL;
          ctx.levels[unassigned] = ctx.depth;
          ctx.reasons[unassigned] = -4 - id;
          ctx.orders[unassigned] = ctx.counter.n++;
          seeds.push((unassigned / this.W) | 0, this.H + (unassigned % this.W));
          changed = true;
        }
      }
      if (changed) {
        const st = this.propagate(grid, seeds, budget - (this.work - startWork), ctx);
        if (st === 'solved') return 'solved';
        if (st === 'budget') return 'budget';
        if (st === 'contradiction') {
          this.jumpTo = this.analyzeConflict(grid, ctx).jumpTo;
          return 'contradiction';
        }
      }
    }
    return 'ok';
  }

  dfs(grid, budget, rng, depth, seedLines, ctx) {
    const startWork = this.work;
    ctx.depth = depth;
    let st = this.propagate(grid, seedLines, budget, ctx);
    if (st === 'solved') return grid;
    if (st === 'contradiction') {
      this.jumpTo = this.analyzeConflict(grid, ctx).jumpTo;
      return null;
    }
    if (st === 'budget') {
      this.dfsOut = true;
      return null;
    }
    const mark = this.trail.length;
    const fail = () => {
      this.restoreTrail(mark);
      return null;
    };
    // Learned nogoods: prune and unit-force before any further work.
    let ngSt = this.applyNogoods(grid, ctx, budget - (this.work - startWork));
    if (ngSt === 'solved') return grid;
    if (ngSt === 'contradiction') return fail();
    if (ngSt === 'budget') {
      this.dfsOut = true;
      return fail();
    }
    this.recount(grid);
    let minLineUnk = Infinity;
    for (let l = 0; l < this.nLines; l++) {
      if (this.lineUnk[l] > 0 && this.lineUnk[l] < minLineUnk) minLineUnk = this.lineUnk[l];
    }
    let unk = this.countUnknown(grid);
    if (unk === 0) return verifyGrid(this.p, grid) ? grid : fail();
    // Placement probing on a tight line, then selective cell probing.
    // Both are gated: while every line is loose, trials neither contradict
    // nor deduce, so probing would only burn the budget.
    if (minLineUnk <= 24) {
      const before = grid.slice();
      st = this.probePlacementsOnce(grid, Math.min(budget - (this.work - startWork), 60000), ctx);
      if (st === 'solved') return grid;
      if (st === 'contradiction') {
        // Placement probing contradicts only if propagation does; the
        // conflicting line is stale, so learn nothing here.
        this.jumpTo = depth;
        return fail();
      }
      this.recordProbeFixes(before, grid, ctx);
      unk = this.countUnknown(grid);
      if (unk === 0) return verifyGrid(this.p, grid) ? grid : fail();
    }
    if (unk <= 1200 || (minLineUnk <= 20 && depth <= 25)) {
      const remaining = Math.max(0, budget - (this.work - startWork));
      const before = grid.slice();
      const ps =
        unk <= 320
          ? this.probe(grid, remaining, 30000, Infinity, ctx)
          : this.probe(grid, Math.min(remaining, 12000), 4000, 48, ctx, 2);
      if (ps === 'solved') return grid;
      if (ps === 'contradiction') {
        this.jumpTo = depth;
        return fail();
      }
      if (ps === 'budget' && unk <= 320) {
        this.dfsOut = true;
        return fail();
      }
      this.recordProbeFixes(before, grid, ctx);
      unk = this.countUnknown(grid);
      if (unk === 0) return verifyGrid(this.p, grid) ? grid : fail();
      ngSt = this.applyNogoods(grid, ctx, budget - (this.work - startWork));
      if (ngSt === 'solved') return grid;
      if (ngSt === 'contradiction') return fail();
      if (ngSt === 'budget') {
        this.dfsOut = true;
        return fail();
      }
      unk = this.countUnknown(grid);
      if (unk === 0) return verifyGrid(this.p, grid) ? grid : fail();
    }
    if (this.work - startWork > budget) {
      this.dfsOut = true;
      return fail();
    }
    this.recount(grid);
    // Child context factory: copies assignment records, records the
    // branch assignments as decisions at depth+1.
    const childCtx = (assigns) => {
      const c2 = {
        levels: ctx.levels.slice(),
        reasons: ctx.reasons.slice(),
        orders: ctx.orders.slice(),
        counter: { n: ctx.counter.n },
        decisions: ctx.decisions.slice(),
        depth: depth + 1,
      };
      for (const [cell, v] of assigns) {
        c2.levels[cell] = depth + 1;
        c2.reasons[cell] = -1;
        c2.orders[cell] = c2.counter.n++;
      }
      if (assigns.length === 1) {
        c2.decisions[depth + 1] = this.litCode(assigns[0][0], assigns[0][1]);
      }
      return c2;
    };
    const tryOptions = (options) => {
      for (const assigns of options) {
        const g = grid.slice();
        const seeds = [];
        for (const [cell, v] of assigns) {
          g[cell] = v;
          seeds.push((cell / this.W) | 0, this.H + (cell % this.W));
        }
        const r = this.dfs(g, budget - (this.work - startWork), rng, depth + 1, seeds, childCtx(assigns));
        if (r) return r;
        if (this.dfsOut) return null;
        if (this.jumpTo >= 0) {
          if (depth > this.jumpTo) return null;
          this.jumpTo = -1;
        }
      }
      return null;
    };
    // Tight line: branch over its placements.
    let line = -1;
    let bestLc = Infinity;
    for (let l = 0; l < this.nLines; l++) {
      if (this.lineUnk[l] > 0 && this.lineLogComp[l] < bestLc) {
        bestLc = this.lineLogComp[l];
        line = l;
      }
    }
    if (line >= 0 && bestLc < Math.log(200)) {
      const ep = this.exactPlacements(line, grid, 200, 200);
      if (ep) {
        const r = tryOptions(ep.options);
        if (r) return r;
        if (ep.complete) return fail();
        if (this.dfsOut) return fail();
        if (this.jumpTo >= 0 && depth > this.jumpTo) return fail();
        this.jumpTo = -1;
      }
    }
    // Otherwise branch on a globally most-confident cell (jitter in top 3).
    // Ensemble prior odds (when set) sharpen the estimate; VSIDS activity
    // (conflict involvement) weights the choice in hybrid/vsids modes.
    let maxAct = 0;
    if (this.branchMode !== 'conf') {
      for (let i = 0; i < this.N; i++) if (this.activity[i] > maxAct) maxAct = this.activity[i];
    }
    let top1 = null;
    let top2 = null;
    let top3 = null;
    for (let i = 0; i < this.N; i++) {
      if (grid[i] !== UNK) continue;
      let pr = this.cellProb(i);
      if (this.priorOdds) {
        const o = (pr / Math.max(1e-6, 1 - pr)) * this.priorOdds[i];
        pr = o / (1 + o);
      }
      const conf = Math.abs(pr - 0.5);
      let score = conf;
      if (this.branchMode === 'vsids') {
        score = this.activity[i] * (0.1 + conf);
      } else if (this.branchMode === 'hybrid') {
        score = conf * (0.3 + (maxAct > 0 ? this.activity[i] / maxAct : 0));
      }
      if (!top1 || score > top1[0]) {
        top3 = top2; top2 = top1; top1 = [score, i, pr];
      } else if (!top2 || score > top2[0]) {
        top3 = top2; top2 = [score, i, pr];
      } else if (!top3 || score > top3[0]) {
        top3 = [score, i, pr];
      }
    }
    if (!top1) return fail();
    const tops = [top1, top2, top3].filter(Boolean);
    const rIdx = this.restartIdx || 0;
    const pickTopProb = rIdx === 0 ? 0.8 : 0.6;
    const pick = rng() < pickTopProb ? tops[0] : tops[(rng() * tops.length) | 0];
    const cell = pick[1];
    let first = pick[2] >= 0.5 ? FIL : EMP;
    const flipProb = 0.05 + 0.03 * (rIdx % 4);
    if (rng() < flipProb) first = first === FIL ? EMP : FIL;
    const r = tryOptions([
      [[cell, first]],
      [[cell, first === FIL ? EMP : FIL]],
    ]);
    if (r) return r;
    return fail();
  }

  searchWithRestarts(baseGrid, totalBudget, seedBase, baseUnit) {
    const startWork = this.work;
    this.useTrail = true;
    let restart = 1;
    let result = null;
    while (this.work - startWork < totalBudget) {
      this.restartIdx = restart - 1;
      const budget = Math.min(
        luby(restart) * baseUnit,
        totalBudget - (this.work - startWork)
      );
      const rng = mulberry32((seedBase ^ Math.imul(restart, 2654435761)) >>> 0);
      this.dfsOut = false;
      this.jumpTo = -1;
      this.trail.length = 0;
      this.markAllDirty();
      const g = baseGrid.slice();
      const ctx = {
        levels: new Int32Array(this.N).fill(-1),
        reasons: new Int32Array(this.N).fill(-2),
        orders: new Int32Array(this.N).fill(-1),
        counter: { n: 0 },
        decisions: [],
        depth: 0,
      };
      // Pre-assign the base grid's fixed cells at level 0 with reason -3
      // (entailed by clues + root probing, both sound).
      for (let i = 0; i < this.N; i++) {
        if (g[i] !== UNK) {
          ctx.levels[i] = 0;
          ctx.reasons[i] = -3;
          ctx.orders[i] = ctx.counter.n++;
        }
      }
      const r = this.dfs(g, budget, rng, 0, null, ctx);
      if (r) {
        result = r;
        break;
      }
      if (!this.dfsOut) break;
      restart++;
      if (restart > 600) break;
    }
    this.useTrail = false;
    this.trail.length = 0;
    this.markAllDirty();
    return result;
  }

  // -------------------------------------------------------------------------
  // Local search over per-line min-flip costs, with cached DP tables.
  // -------------------------------------------------------------------------
  lsTables(line, grid, cache) {
    const ent = cache[line];
    if (ent && ent.ver === this.lsVer[line]) return ent;
    const auto = this.autos[line];
    const { S, start, emptyNext, fillNext, accept } = auto;
    const idx = this.lineCells[line];
    const n = idx.length;
    const INF = 1e9;
    const F = ent ? ent.F : new Float64Array((n + 1) * S);
    const B = ent ? ent.B : new Float64Array((n + 1) * S);
    F.fill(INF);
    B.fill(INF);
    F[start] = 0;
    for (let t = 0; t < n; t++) {
      const cur = grid[idx[t]];
      const cF = cur === FIL ? 0 : 1;
      const cE = cur === EMP ? 0 : 1;
      const row = t * S;
      const nrow = (t + 1) * S;
      for (let s = 0; s < S; s++) {
        const fv = F[row + s];
        if (fv >= INF) continue;
        const ne = emptyNext[s];
        if (ne >= 0 && fv + cE < F[nrow + ne]) F[nrow + ne] = fv + cE;
        const nf = fillNext[s];
        if (nf >= 0 && fv + cF < F[nrow + nf]) F[nrow + nf] = fv + cF;
      }
    }
    for (let s = 0; s < S; s++) if (accept[s]) B[n * S + s] = 0;
    for (let t = n - 1; t >= 0; t--) {
      const cur = grid[idx[t]];
      const cF = cur === FIL ? 0 : 1;
      const cE = cur === EMP ? 0 : 1;
      const row = t * S;
      const nrow = (t + 1) * S;
      for (let s = 0; s < S; s++) {
        let best = INF;
        const ne = emptyNext[s];
        if (ne >= 0 && B[nrow + ne] + cE < best) best = B[nrow + ne] + cE;
        const nf = fillNext[s];
        if (nf >= 0 && B[nrow + nf] + cF < best) best = B[nrow + nf] + cF;
        B[row + s] = best;
      }
    }
    let cost = INF;
    for (let s = 0; s < S; s++) if (accept[s] && F[n * S + s] < cost) cost = F[n * S + s];
    const out = { F, B, cost, ver: this.lsVer[line] };
    cache[line] = out;
    return out;
  }

  // [cost if forced FIL, cost if forced EMP] at position t of line.
  lsForced(line, grid, cache, t) {
    const ent = this.lsTables(line, grid, cache);
    const auto = this.autos[line];
    const { S, emptyNext, fillNext } = auto;
    const idx = this.lineCells[line];
    const cur = grid[idx[t]];
    const cF = cur === FIL ? 0 : 1;
    const cE = cur === EMP ? 0 : 1;
    const row = t * S;
    const nrow = (t + 1) * S;
    let costF = 1e9;
    let costE = 1e9;
    for (let s = 0; s < S; s++) {
      const fv = ent.F[row + s];
      if (fv >= 1e9) continue;
      const nf = fillNext[s];
      if (nf >= 0) {
        const v = fv + cF + ent.B[nrow + nf];
        if (v < costF) costF = v;
      }
      const ne = emptyNext[s];
      if (ne >= 0) {
        const v = fv + cE + ent.B[nrow + ne];
        if (v < costE) costE = v;
      }
    }
    return [costF, costE];
  }

  localSearch(partial, maxMoves, seed, noise, workCap = Infinity) {
    const lsStartWork = this.work;
    const rng = mulberry32(seed);
    const g = partial.slice();
    this.refreshStats(g);
    let filCount = 0;
    let known = 0;
    for (let i = 0; i < this.N; i++) {
      if (g[i] === FIL) { filCount++; known++; }
      else if (g[i] === EMP) known++;
    }
    const density = known > 0 ? filCount / known : 0.5;
    for (let i = 0; i < this.N; i++) {
      if (g[i] === UNK) {
        const pr = this.cellProb(i);
        const base = pr > 0.001 && pr < 0.999 ? pr : density;
        g[i] = rng() < noise ? (rng() < base ? FIL : EMP) : base >= 0.5 ? FIL : EMP;
      }
    }
    this.lsVer = new Int32Array(this.nLines);
    const cache = new Array(this.nLines).fill(null);
    const costs = new Int32Array(this.nLines);
    let total = 0;
    for (let l = 0; l < this.nLines; l++) {
      costs[l] = this.lsTables(l, g, cache).cost;
      total += costs[l];
    }
    let best = g.slice();
    let bestTotal = total;
    let sinceImprove = 0;
    const tabu = new Int32Array(this.N);
    const bumpCell = (cell) => {
      const x = cell % this.W;
      const y = (cell / this.W) | 0;
      this.lsVer[y]++;
      this.lsVer[this.H + x]++;
    };
    const recomputeCosts = () => {
      total = 0;
      for (let l = 0; l < this.nLines; l++) {
        costs[l] = this.lsTables(l, g, cache).cost;
        total += costs[l];
      }
    };
    for (let move = 0; move < maxMoves && total > 0; move++) {
      // Charge each move to the work budget (a move costs roughly two
      // line-table DPs plus delta evaluation), so local search cannot
      // burn wall time outside the budget that bounds the whole run.
      this.work += 4;
      if (this.work - lsStartWork > workCap) break;
      // Pick a random violated line.
      let line = -1;
      for (let tries = 0; tries < 30; tries++) {
        const l = (rng() * this.nLines) | 0;
        if (costs[l] > 0) { line = l; break; }
      }
      if (line < 0) {
        for (let l = 0; l < this.nLines; l++) if (costs[l] > 0) { line = l; break; }
      }
      if (line < 0) break;
      const idx = this.lineCells[line];
      const n = idx.length;
      const lineEnt = this.lsTables(line, g, cache);
      const doReplace = rng() < 0.22;
      let applied = false;
      if (doReplace) {
        // Best whole-line replacement: DP minimizing sum of perpendicular
        // cost deltas (exact: each perpendicular line sees one changed cell).
        const auto = this.autos[line];
        const { S, start, emptyNext, fillNext, accept } = auto;
        const wF = new Float64Array(n);
        const wE = new Float64Array(n);
        const perpCostsF = new Float64Array(n);
        const perpCostsE = new Float64Array(n);
        const perpOf = new Int32Array(n);
        for (let t = 0; t < n; t++) {
          const cell = idx[t];
          const perp = this.perpLine(line, t);
          perpOf[t] = perp;
          const pt = line < this.H ? ((cell / this.W) | 0) : cell % this.W;
          const [pF, pE] = this.lsForced(perp, g, cache, pt);
          perpCostsF[t] = pF;
          perpCostsE[t] = pE;
          const pc = costs[perp];
          wF[t] = pF - pc;
          wE[t] = pE - pc;
        }
        const INF = 1e18;
        const D = new Float64Array((n + 1) * S).fill(INF);
        const par = new Int32Array((n + 1) * S).fill(-1);
        const parVal = new Int8Array((n + 1) * S);
        D[start] = 0;
        for (let t = 0; t < n; t++) {
          const row = t * S;
          const nrow = (t + 1) * S;
          for (let s = 0; s < S; s++) {
            const dv = D[row + s];
            if (dv >= INF) continue;
            const ne = emptyNext[s];
            if (ne >= 0 && dv + wE[t] < D[nrow + ne]) {
              D[nrow + ne] = dv + wE[t];
              par[nrow + ne] = s;
              parVal[nrow + ne] = EMP;
            }
            const nf = fillNext[s];
            if (nf >= 0 && dv + wF[t] < D[nrow + nf]) {
              D[nrow + nf] = dv + wF[t];
              par[nrow + nf] = s;
              parVal[nrow + nf] = FIL;
            }
          }
        }
        let endS = -1;
        let endV = INF;
        for (let s = 0; s < S; s++) {
          if (accept[s] && D[n * S + s] < endV) {
            endV = D[n * S + s];
            endS = s;
          }
        }
        const delta = endV - lineEnt.cost;
        if (endS >= 0 && (delta < 0 || (delta === 0 && rng() < 0.25))) {
          const pat = new Int8Array(n);
          let s = endS;
          for (let t = n - 1; t >= 0; t--) {
            pat[t] = parVal[(t + 1) * S + s];
            s = par[(t + 1) * S + s];
          }
          for (let t = 0; t < n; t++) {
            const cell = idx[t];
            if (g[cell] !== pat[t]) {
              g[cell] = pat[t];
              bumpCell(cell);
              tabu[cell] = move + 5 + ((rng() * 8) | 0);
            }
            costs[perpOf[t]] = pat[t] === FIL ? perpCostsF[t] : perpCostsE[t];
          }
          costs[line] = 0;
          total += delta;
          applied = true;
        }
      }
      if (!applied) {
        // Single-flip min-conflicts move with exact deltas.
        let bestDelta = Infinity;
        let bestT = -1;
        const walk = rng() < 0.1;
        const order = [];
        for (let t = 0; t < n; t++) order.push(t);
        for (let i = order.length - 1; i > 0; i--) {
          const j = (rng() * (i + 1)) | 0;
          [order[i], order[j]] = [order[j], order[i]];
        }
        for (const t of order) {
          const cell = idx[t];
          const [cF, cE] = this.lsForced(line, g, cache, t);
          const flipLine = g[cell] === FIL ? cE : cF;
          const perp = this.perpLine(line, t);
          const pt = line < this.H ? ((cell / this.W) | 0) : cell % this.W;
          const [pF, pE] = this.lsForced(perp, g, cache, pt);
          const flipPerp = g[cell] === FIL ? pE : pF;
          const delta = flipLine - lineEnt.cost + (flipPerp - costs[perp]);
          const isTabu = tabu[cell] > move;
          if (isTabu && total + delta >= bestTotal) continue;
          if (delta < bestDelta || (delta === bestDelta && rng() < 0.5)) {
            bestDelta = delta;
            bestT = t;
            if (walk) break;
          }
        }
        if (bestT < 0) continue;
        const cell = idx[bestT];
        g[cell] = g[cell] === FIL ? EMP : FIL;
        bumpCell(cell);
        tabu[cell] = move + 7 + ((rng() * 10) | 0);
        const perp = this.perpLine(line, bestT);
        costs[line] = this.lsTables(line, g, cache).cost;
        costs[perp] = this.lsTables(perp, g, cache).cost;
        total += bestDelta;
      }
      if (total < bestTotal) {
        bestTotal = total;
        best = g.slice();
        sinceImprove = 0;
        if (total === 0) break;
      } else {
        sinceImprove++;
      }
      if (sinceImprove > 2500) {
        // Restart from the best grid with a perturbation.
        g.set(best);
        const flips = 6 + ((rng() * 14) | 0);
        for (let k = 0; k < flips; k++) {
          const l = (rng() * this.nLines) | 0;
          const ii = this.lineCells[l];
          const cell = ii[(rng() * ii.length) | 0];
          g[cell] = g[cell] === FIL ? EMP : FIL;
          bumpCell(cell);
        }
        recomputeCosts();
        sinceImprove = 0;
      }
    }
    if (bestTotal === 0 && verifyGrid(this.p, best)) return best;
    if (total === 0 && verifyGrid(this.p, g)) return g;
    this.lsBest = best;
    this.lsBestTotal = bestTotal;
    return null;
  }

  // One randomized decimation run: repeatedly fix a most-confident cell
  // (seeded pick among the top few) and propagate. Returns the grid.
  decimateRun(base, rng, maxFixes, workLimit = Infinity) {
    const g = base.slice();
    let fixes = 0;
    while (fixes < maxFixes) {
      if (this.work > workLimit) break;
      this.recount(g);
      // Charge the O(N) candidate scan to the work budget; without it
      // decimation burns several times its counted line solves.
      this.work += Math.max(6, (this.N / 200) | 0);
      // Top 5 by confidence (ties: lower index first), selected in one
      // pass — same order a full sort would give, without the sort cost.
      const top = [];
      for (let i = 0; i < this.N; i++) {
        if (g[i] !== UNK) continue;
        const pr = this.cellProb(i);
        const conf = Math.abs(pr - 0.5);
        let pos = top.length;
        while (pos > 0 && top[pos - 1][0] < conf) pos--;
        if (pos < 5) {
          top.splice(pos, 0, [conf, i, pr]);
          if (top.length > 5) top.length = 5;
        }
      }
      if (top.length === 0) break;
      const pick = top[(rng() * top.length) | 0];
      g[pick[1]] = pick[2] >= 0.5 ? FIL : EMP;
      fixes++;
      const st = this.propagate(g, [(pick[1] / this.W) | 0, this.H + (pick[1] % this.W)], 100000);
      if (st === 'contradiction') return { g, fixes, contra: true };
      if (st === 'solved') return { g, fixes, solved: true };
    }
    return { g, fixes };
  }

  // Ensemble decimation: several jittered runs vote on cell values;
  // the votes become prior odds for DFS branching. Returns a solved
  // grid if a run finds one, else null (priors set on this.priorOdds).
  ensemblePriors(base, seedBase, runs, workCap = Infinity) {
    const startWork = this.work;
    const votes = new Int32Array(this.N);
    const fixedCount = new Int32Array(this.N);
    for (let r = 0; r < runs; r++) {
      if (this.work - startWork > workCap) break;
      this.markAllDirty();
      const res = this.decimateRun(base, mulberry32((seedBase ^ Math.imul(r + 1, 40503)) >>> 0), 900, startWork + workCap);
      if (res.solved) return res.g;
      for (let i = 0; i < this.N; i++) {
        if (base[i] === UNK && res.g[i] !== UNK) {
          fixedCount[i]++;
          votes[i] += res.g[i] === FIL ? 1 : -1;
        }
      }
    }
    this.priorOdds = new Float64Array(this.N).fill(1);
    for (let i = 0; i < this.N; i++) {
      if (fixedCount[i] === 0) continue;
      const pVote = Math.min(0.98, Math.max(0.02, (votes[i] + runs) / (2 * runs)));
      this.priorOdds[i] = pVote / (1 - pVote);
    }
    this.markAllDirty();
    return null;
  }

  // Fix candidate cells (ordered by confidence) keeping the grid
  // propagation-consistent: greedy bisection with propagate as oracle.
  // Returns the propagated grid with accepted cells fixed.
  fixByBisection(base, cells, workCap = Infinity) {
    const startWork = this.work;
    let g = base.slice();
    const testChunk = (chunk) => {
      const g2 = g.slice();
      const seeds = [];
      for (const [cell, v] of chunk) {
        g2[cell] = v;
        seeds.push((cell / this.W) | 0, this.H + (cell % this.W));
      }
      const st = this.propagate(g2, seeds, 100000);
      if (st === 'contradiction') return null;
      return g2;
    };
    const accept = (chunk) => {
      if (chunk.length === 0) return;
      const g2 = testChunk(chunk);
      if (g2) {
        g = g2;
        return;
      }
      if (chunk.length === 1) return;
      const mid = chunk.length >> 1;
      accept(chunk.slice(0, mid));
      accept(chunk.slice(mid));
    };
    const CH = 320;
    for (let k = 0; k < cells.length; k += CH) {
      if (this.work - startWork > workCap) break;
      accept(cells.slice(k, k + CH));
      if (this.countUnknown(g) === 0) break;
    }
    return g;
  }

  // Extract a conflict core over candidate fixed cells: run root
  // propagation + probing with candidate cells as level-0 decisions;
  // on contradiction return the core's cells (subset of candidates).
  extractCore(base, fixedCells) {
    const ctx = {
      levels: new Int32Array(this.N).fill(-1),
      reasons: new Int32Array(this.N).fill(-2),
      orders: new Int32Array(this.N).fill(-1),
      counter: { n: 0 },
      decisions: [],
      depth: 0,
    };
    const g = base.slice();
    for (let i = 0; i < this.N; i++) {
      if (g[i] !== UNK) {
        ctx.levels[i] = 0;
        ctx.reasons[i] = -3;
        ctx.orders[i] = ctx.counter.n++;
      }
    }
    const candSet = new Set();
    for (const [cell, v] of fixedCells) {
      g[cell] = v;
      ctx.levels[cell] = 1;
      ctx.reasons[cell] = -1;
      ctx.orders[cell] = ctx.counter.n++;
      candSet.add(cell);
    }
    ctx.depth = 1;
    this.lastCore = null;
    return this.coreSearch(g, ctx, candSet, 0);
  }

  // Stronger core oracle: run DFS itself with candidates as level-1
  // decisions. Exhaustion yields a conflict core over candidates.
  extractCoreDFS(base, fixedCells, budget = 30000) {
    const ctx = {
      levels: new Int32Array(this.N).fill(-1),
      reasons: new Int32Array(this.N).fill(-2),
      orders: new Int32Array(this.N).fill(-1),
      counter: { n: 0 },
      decisions: [],
      depth: 1,
    };
    const g = base.slice();
    for (let i = 0; i < this.N; i++) {
      if (g[i] !== UNK) {
        ctx.levels[i] = 0;
        ctx.reasons[i] = -3;
        ctx.orders[i] = ctx.counter.n++;
      }
    }
    const candSet = new Set();
    for (const [cell, v] of fixedCells) {
      g[cell] = v;
      ctx.levels[cell] = 1;
      ctx.reasons[cell] = -1;
      ctx.orders[cell] = ctx.counter.n++;
      candSet.add(cell);
    }
    this.lastCore = null;
    this.dfsOut = false;
    this.jumpTo = -1;
    this.useTrail = true;
    this.trail.length = 0;
    this.markAllDirty();
    const rng = mulberry32(0xC0FFEE);
    const r = this.dfs(g, budget, rng, 1, null, ctx);
    if (r) return r;
    if (this.dfsOut) return null;
    return this.coreCells(candSet);
  }

  coreSearch(g, ctx, candSet, depth) {
    let st = this.propagate(g, null, 100000, ctx);
    if (st === 'contradiction') {
      this.analyzeConflict(g, ctx);
      return this.coreCells(candSet);
    }
    if (st === 'solved') return 'solved';
    for (let round = 0; round < 8; round++) {
      st = this.applyNogoods(g, ctx);
      if (st === 'contradiction') return this.coreCells(candSet);
      if (st === 'solved') return 'solved';
      this.recount(g);
      let before = g.slice();
      st = this.probePlacementsOnce(g, 60000, ctx);
      if (st === 'contradiction') return this.coreCells(candSet);
      if (st === 'solved') return 'solved';
      this.recordProbeFixes(before, g, ctx);
      st = this.applyNogoods(g, ctx);
      if (st === 'contradiction') return this.coreCells(candSet);
      this.recount(g);
      before = g.slice();
      st = this.probe(g, 80000, 4000, 64, ctx, 2);
      if (st === 'contradiction') return this.coreCells(candSet);
      if (st === 'solved') return 'solved';
      this.recordProbeFixes(before, g, ctx);
      st = this.applyNogoods(g, ctx);
      if (st === 'contradiction') return this.coreCells(candSet);
      if (st === 'solved') return 'solved';
    }
    if (depth >= 3) return null;
    // Branch on the most confident unknown cell; combine sub-cores.
    this.recount(g);
    let cell = -1;
    let bestConf = -1;
    for (let i = 0; i < this.N; i++) {
      if (g[i] !== UNK) continue;
      const conf = Math.abs(this.cellProb(i) - 0.5);
      if (conf > bestConf) {
        bestConf = conf;
        cell = i;
      }
    }
    if (cell < 0) return null;
    const cores = [];
    for (const v of [FIL, EMP]) {
      const g2 = g.slice();
      g2[cell] = v;
      const ctx2 = {
        levels: ctx.levels.slice(),
        reasons: ctx.reasons.slice(),
        orders: ctx.orders.slice(),
        counter: { n: ctx.counter.n },
        decisions: ctx.decisions.slice(),
        depth: ctx.depth + 1,
      };
      ctx2.levels[cell] = ctx.depth + 1;
      ctx2.reasons[cell] = -1;
      ctx2.orders[cell] = ctx2.counter.n++;
      const core = this.coreSearch(g2, ctx2, candSet, depth + 1);
      if (core === 'solved') return 'solved';
      if (!core) return null;
      cores.push(core);
    }
    const union = new Set([...cores[0], ...cores[1]]);
    union.delete(cell);
    return [...union];
  }

  coreCells(candSet) {
    if (!this.lastCore) return null;
    const cells = [];
    for (const code of this.lastCore) {
      const cell = (code / 2) | 0;
      if (candSet.has(cell)) cells.push(cell);
    }
    return cells.length > 0 ? cells : null;
  }

  // Large-puzzle pipeline: ensemble priors -> local search -> agreement
  // fixing by bisection -> conflict-core repair -> DFS. All budgets are
  // work counts (deterministic), capped by budgetWork.
  solveLarge(base, seedBase, budgetWork) {
    const startWork = this.work;
    const remaining = () => budgetWork - (this.work - startWork);
    // Ensemble priors are worth their cost only when the budget can
    // still fund the phases that consume them.
    if (budgetWork >= 40000) {
      const ens = this.ensemblePriors(base, seedBase, 3, (budgetWork * 0.35) | 0);
      if (ens) return ens;
    }
    this.recount(base);
    const start = base.slice();
    const prArr = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) {
      let pr = this.cellProb(i);
      if (this.priorOdds) {
        const o = (pr / Math.max(1e-6, 1 - pr)) * this.priorOdds[i];
        pr = o / (1 + o);
      }
      prArr[i] = pr;
      if (start[i] === UNK) start[i] = pr >= 0.5 ? FIL : EMP;
    }
    const lsWork = Math.min(16000, Math.max(3000, (remaining() / 4) | 0));
    let r = this.localSearch(start, (lsWork / 4) | 0, (seedBase ^ 0x9e3779b9) >>> 0, 0.15, lsWork);
    if (r) return r;
    if (!this.lsBest) return this.searchWithRestarts(base, Math.max(0, remaining()), seedBase, 60000);
    const lsBest = this.lsBest.slice();
    const agree = [];
    for (let i = 0; i < this.N; i++) {
      if (base[i] !== UNK) continue;
      const prVal = prArr[i] >= 0.5 ? FIL : EMP;
      if (lsBest[i] === prVal) agree.push([Math.abs(prArr[i] - 0.5), i, lsBest[i]]);
    }
    agree.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const confOf = new Map(agree.map(([c, i]) => [i, c]));
    const cells = agree.slice(0, 2600).map(([, i, v]) => [i, v]);
    let g = this.fixByBisection(base, cells, Math.min(20000, Math.max(4000, (remaining() / 4) | 0)));
    if (this.countUnknown(g) === 0) return verifyGrid(this.p, g) ? g : null;
    let fixed = cells.filter(([i, v]) => g[i] === v);
    for (let round = 0; round < 3; round++) {
      for (let iter = 0; iter < 240; iter++) {
        if (remaining() < 12000) break;
        const core = this.extractCoreDFS(base, fixed, Math.min(30000, Math.max(6000, remaining())));
        if (core instanceof Int8Array) return core;
        if (!core) break;
        core.sort((a, b) => (confOf.get(a) ?? 0) - (confOf.get(b) ?? 0));
        const dropSet = new Set(core.slice(0, 3));
        fixed = fixed.filter(([i]) => !dropSet.has(i));
      }
      g = base.slice();
      for (const [i, v] of fixed) g[i] = v;
      const st = this.propagate(g, null, Math.min(100000, Math.max(4000, remaining())));
      if (st === 'solved') return g;
      if (st === 'contradiction') break;
      const beforeWork = this.work;
      r = this.searchWithRestarts(g, Math.min(Math.max(0, remaining()), 280000), (seedBase ^ Math.imul(round + 1, 0x85ebca6b)) >>> 0, 60000);
      if (r) return r;
      // Quick exhaustion means the fixed set is still unsatisfiable:
      // run more core-repair rounds. A long search means it is likely
      // sound but hard; fall through to the generic phases.
      if (this.work - beforeWork > 60000) break;
      if (remaining() < 12000) break;
    }
    if (remaining() > 20000) {
      const lsWork2 = Math.min(12000, Math.max(3000, (remaining() / 4) | 0));
      r = this.localSearch(base, (lsWork2 / 4) | 0, (seedBase ^ 0x27d4eb2f) >>> 0, 0.3, lsWork2);
      if (r) return r;
    }
    if (remaining() > 0) {
      r = this.searchWithRestarts(base, remaining(), (seedBase ^ 0xc2b2ae35) >>> 0, 30000);
      if (r) return r;
    }
    return null;
  }

  // Full pipeline. Budgets are in line-solve work units.
  solve(seedBase, budgetWork = 1600000) {
    const grid = new Int8Array(this.N);
    let st = this.propagate(grid, null, 100000);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    const unk0 = this.countUnknown(grid);
    if (this.N > 2500 && unk0 > 1200) {
      return this.solveLarge(grid, seedBase, budgetWork);
    }
    const startWork = this.work;
    const remaining = () => budgetWork - (this.work - startWork);
    // Phase A: root probing (skip when propagation nearly finished;
    // DFS probing handles the endgame).
    if (unk0 > 40) {
      st = this.probe(grid, Math.min(160000, Math.max(0, remaining())), 40000);
      if (st === 'solved') return grid;
      if (st === 'contradiction') return null;
    }
    const base = grid.slice();
    // Phase B: DFS with probing at every node, Luby restarts.
    let r = this.searchWithRestarts(base, Math.min(400000, Math.max(0, remaining())), seedBase, 60000);
    if (r) return r;
    // Phase C: local search (several seeds / noise levels).
    const noises = [0, 0.15, 0.35, 0.6];
    for (let s = 0; s < noises.length; s++) {
      if (remaining() < 12000) break;
      const lsWork = Math.min(16000, Math.max(3000, (remaining() / 8) | 0));
      r = this.localSearch(base, (lsWork / 4) | 0, (seedBase ^ Math.imul(s + 1, 2246822519)) >>> 0, noises[s], lsWork);
      if (r) return r;
    }
    // Phase D: longer DFS.
    if (remaining() > 0) {
      r = this.searchWithRestarts(base, Math.min(900000, remaining()), seedBase ^ 0x85ebca6b, 30000);
      if (r) return r;
    }
    // Phase G: local search, longer.
    for (let s = 0; s < 3; s++) {
      if (remaining() < 12000) break;
      const lsWork = Math.min(20000, Math.max(3000, (remaining() / 6) | 0));
      r = this.localSearch(base, (lsWork / 4) | 0, (seedBase ^ Math.imul(s + 11, 3266489917)) >>> 0, 0.25 + 0.2 * s, lsWork);
      if (r) return r;
    }
    return null;
  }

  fallback(seedBase, moves = 15000) {
    const grid = new Int8Array(this.N);
    this.propagate(grid, null, 100000);
    if (moves === 0 && this.lsBest) return this.lsBest;
    if (moves > 0) {
      const r = this.localSearch(grid, moves, seedBase ^ 0x27d4eb2f, 0.1, moves * 4);
      if (r) return r;
      if (this.lsBest) return this.lsBest;
    }
    this.recount(grid);
    for (let i = 0; i < this.N; i++) {
      if (grid[i] === UNK) grid[i] = this.cellProb(i) >= 0.5 ? FIL : EMP;
    }
    return grid;
  }
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FIL ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// Compatibility wrapper (boolean solve + counts) for tests.
function solveLine(cells, auto, out, marg) {
  const ok = solveLineBool(cells, auto, out);
  if (!ok) return { ok: false, logComp: -Infinity };
  const logComp = lineCounts(cells, auto, marg);
  return { ok: true, logComp };
}

export {
  UNK,
  FIL,
  EMP,
  Solver,
  parsePuzzle,
  verifyGrid,
  gridText,
  hashText,
  buildAutomaton,
  solveLine,
  solveLineBool,
  lineCounts,
  clueOfLine,
  sameClue,
  mulberry32,
};
