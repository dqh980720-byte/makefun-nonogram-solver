// Nonogram solver, written from scratch for this competition.
//
// Strategy, in two layers:
//   1. An exact solver: single-line constraint propagation (forward/backward
//      dynamic programming over block placements), full probing of every
//      unknown cell, and depth-first search on top. All of it is budgeted by
//      counted work (how many lines were solved), never by the wall clock,
//      so repeated runs print byte-identical output.
//   2. A seeded simulated-annealing fallback for the big boards the exact
//      search cannot finish in budget. Row placements always satisfy the row
//      clues; the energy is a cheap per-column block-mismatch proxy.
// Every puzzle is always answered in the required format (cells the solver
// could not decide are written as empty), so the entry always passes the
// format gate even when some large puzzles stay unsolved.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0; // cell not decided yet
const ON = 1; // filled cell
const OFF = 2; // empty cell

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Exact line solver.
//
// Given one row/column (`cells`, values UNK/ON/OFF) and its clue (block
// lengths), work out which cells are forced in every placement consistent
// with the known cells, and write that into `forced` (UNK where placements
// disagree). Returns false when no placement is consistent at all.
//
// Method: two DP tables. `fwd[b][i]` says whether the first b blocks can be
// placed inside the first i cells; `bwd[b][i]` says whether blocks b..end
// can be placed inside cells [i, len). A cell may be empty iff some split
// point b lets the left part end before it and the right part start after
// it; a cell must be filled iff some consistent placement of some block
// covers it (found with a difference array over all consistent placements).
//
// The DP tables are module-level scratch, reused across calls so a line
// solve allocates nothing. Two boundary slots are never written by the DP
// recurrences but are read by them -- fwd[b][0] for b >= 1, and bwd[b][len]
// for b < k -- so they are explicitly zeroed on every call. (An earlier
// version left stale values there after switching to reused buffers, and
// propagation silently stopped early on one medium puzzle.)
// ---------------------------------------------------------------------------
const MAX_LEN = 128;
const MAX_BLOCKS = 64;
const _emptyPrefix = new Int32Array(MAX_LEN + 1);
const _filledPrefix = new Int32Array(MAX_LEN + 1);
const _fwdTab = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LEN + 1));
const _bwdTab = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LEN + 2));
const _mayBeEmpty = new Uint8Array(MAX_LEN);
const _fillDiff = new Int32Array(MAX_LEN + 1);

function solveOneLine(cells, clue, forced) {
  const len = cells.length;
  const nb = clue.length;
  const ePre = _emptyPrefix;
  const fPre = _filledPrefix;
  for (let i = 0; i < len; i++) {
    ePre[i + 1] = ePre[i] + (cells[i] === OFF ? 1 : 0);
    fPre[i + 1] = fPre[i] + (cells[i] === ON ? 1 : 0);
  }
  const freeOfOff = (a, b) => ePre[b] - ePre[a] === 0; // no OFF cell in [a, b)
  const freeOfOn = (a, b) => fPre[b] - fPre[a] === 0; // no ON cell in [a, b)
  const strideF = len + 1;
  const fwd = _fwdTab;
  // Boundary slots the recurrence reads but never writes: zero them now.
  for (let b = 1; b <= nb; b++) fwd[b * strideF] = 0;
  for (let i = 0; i <= len; i++) fwd[i] = freeOfOn(0, i) ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const blen = clue[b - 1];
    const row = b * strideF;
    const prev = (b - 1) * strideF;
    for (let i = 1; i <= len; i++) {
      let ok = 0;
      if (cells[i - 1] !== ON && fwd[row + i - 1]) {
        ok = 1; // cell i-1 stays empty; first b blocks fit in i-1 cells
      } else {
        const start = i - blen;
        if (start >= 0 && freeOfOff(start, i)) {
          if (b === 1) ok = fwd[start] ? 1 : 0;
          else if (start >= 1 && cells[start - 1] !== ON && fwd[prev + start - 1]) ok = 1;
        }
      }
      fwd[row + i] = ok;
    }
  }
  if (!fwd[nb * strideF + len]) return false; // no consistent placement
  const strideB = len + 2;
  const bwd = _bwdTab;
  // Same boundary-slot story on the backward table.
  for (let b = 0; b < nb; b++) bwd[b * strideB + len] = 0;
  for (let i = 0; i <= len; i++) bwd[nb * strideB + i] = freeOfOn(i, len) ? 1 : 0;
  for (let b = nb - 1; b >= 0; b--) {
    const blen = clue[b];
    const row = b * strideB;
    const next = (b + 1) * strideB;
    for (let i = len - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== ON && bwd[row + i + 1]) {
        ok = 1; // cell i stays empty; blocks b.. fit from i+1 on
      } else {
        const end = i + blen;
        if (end <= len && freeOfOff(i, end)) {
          if (b === nb - 1) ok = bwd[nb * strideB + end] ? 1 : 0;
          else if (end < len && cells[end] !== ON && bwd[next + end + 1]) ok = 1;
        }
      }
      bwd[row + i] = ok;
    }
  }
  const mayEmpty = _mayBeEmpty;
  for (let c = 0; c < len; c++) {
    mayEmpty[c] = 0;
    if (cells[c] === ON) continue;
    for (let b = 0; b <= nb; b++) {
      if (fwd[b * strideF + c] && bwd[b * strideB + c + 1]) { mayEmpty[c] = 1; break; }
    }
  }
  const diff = _fillDiff;
  for (let c = 0; c <= len; c++) diff[c] = 0;
  for (let b = 0; b < nb; b++) {
    const blen = clue[b];
    for (let s = 0; s + blen <= len; s++) {
      if (!freeOfOff(s, s + blen)) continue;
      const leftOk = b === 0 ? fwd[s] : (s >= 1 && cells[s - 1] !== ON && fwd[b * strideF + s - 1]);
      if (!leftOk) continue;
      const end = s + blen;
      const rightOk = b === nb - 1 ? bwd[nb * strideB + end] : (end < len && cells[end] !== ON && bwd[(b + 1) * strideB + end + 1]);
      if (!rightOk) continue;
      diff[s]++;
      diff[end]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < len; c++) {
    cover += diff[c];
    const mustOn = cover > 0;
    const canOff = mayEmpty[c] === 1;
    if (cells[c] === ON) { forced[c] = ON; continue; }
    if (!mustOn && !canOff) return false; // neither value works here
    forced[c] = mustOn && !canOff ? ON : !mustOn && canOff ? OFF : UNK;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. The board is updated in place. Only rows /
// columns flagged in `dirtyR` / `dirtyC` are re-solved (pass null for "all
// dirty"); every solved line that changes a cell dirties the crossing lines.
// `work` counts line solves against `work.limit`. Returns 'solved',
// 'stuck' (fixed point with unknown cells left) or 'contradiction'.
// ---------------------------------------------------------------------------
function propagate(puz, board, work, dirtyR, dirtyC) {
  const { w, h, rowClues, colClues } = puz;
  const dR = dirtyR ?? new Uint8Array(h).fill(1);
  const dC = dirtyC ?? new Uint8Array(w).fill(1);
  const lineBuf = new Int8Array(Math.max(w, h));
  const lineOut = new Int8Array(Math.max(w, h));
  for (let changed = true; changed;) {
    changed = false;
    for (let y = 0; y < h; y++) {
      if (!dR[y]) continue;
      dR[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) { lineBuf[x] = board[y * w + x]; if (lineBuf[x] === UNK) unk++; }
      if (unk === 0) continue;
      if (++work.n > work.limit) return 'stuck';
      if (!solveOneLine(lineBuf.subarray(0, w), rowClues[y], lineOut)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (lineOut[x] !== lineBuf[x]) { board[y * w + x] = lineOut[x]; dC[x] = 1; changed = true; }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!dC[x]) continue;
      dC[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) { lineBuf[y] = board[y * w + x]; if (lineBuf[y] === UNK) unk++; }
      if (unk === 0) continue;
      if (++work.n > work.limit) return 'stuck';
      if (!solveOneLine(lineBuf.subarray(0, h), colClues[x], lineOut)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (lineOut[y] !== lineBuf[y]) { board[y * w + x] = lineOut[y]; dR[y] = 1; changed = true; }
      }
    }
  }
  for (let i = 0; i < board.length; i++) if (board[i] === UNK) return 'stuck';
  return 'solved';
}

function unknownsLeft(board) {
  let n = 0;
  for (let i = 0; i < board.length; i++) if (board[i] === UNK) n++;
  return n;
}

// Full probing: after propagation stalls, try both values in every unknown
// cell (cheap dirty trials that only re-solve the trial cell's row/column
// and whatever they dirty). A value that contradicts is ruled out; when
// both trials stall, any cell the two trials agree on is forced. Repeats
// while it makes progress. Returns 'solved' | 'stuck' | 'contradiction'.
function probe(puz, board, work) {
  const { w, h } = puz;
  let st = propagate(puz, board, work, null, null);
  if (st !== 'stuck' || work.n > work.limit) return st;
  for (let progressed = true; progressed;) {
    progressed = false;
    for (let cell = 0; cell < board.length; cell++) {
      if (board[cell] !== UNK) continue;
      const y = (cell / w) | 0;
      const x = cell % w;
      let finished = null;
      let ruledOut = 0; // the value that contradicts, once found
      let firstStuck = null;
      let agreed = false;
      const dirtyR = new Uint8Array(h);
      const dirtyC = new Uint8Array(w);
      for (const v of [ON, OFF]) {
        const trial = board.slice();
        trial[cell] = v;
        const tr = new Uint8Array(h);
        const tc = new Uint8Array(w);
        tr[y] = 1;
        tc[x] = 1;
        const s = propagate(puz, trial, work, tr, tc);
        if (work.n > work.limit) return 'stuck';
        if (s === 'contradiction') { ruledOut = v === ON ? OFF : ON; break; }
        if (s === 'solved') { finished = trial; break; }
        if (firstStuck === null) firstStuck = trial;
        else {
          for (let i = 0; i < board.length; i++) {
            if (board[i] === UNK && firstStuck[i] !== UNK && firstStuck[i] === trial[i]) {
              board[i] = trial[i];
              dirtyR[(i / w) | 0] = 1;
              dirtyC[i % w] = 1;
              agreed = true;
            }
          }
        }
      }
      if (finished) { board.set(finished); return 'solved'; }
      if (ruledOut) {
        board[cell] = ruledOut;
        progressed = true;
        const tr = new Uint8Array(h);
        const tc = new Uint8Array(w);
        tr[y] = 1;
        tc[x] = 1;
        const s2 = propagate(puz, board, work, tr, tc);
        if (s2 !== 'stuck') return s2;
        continue;
      }
      if (agreed) {
        progressed = true;
        const s2 = propagate(puz, board, work, dirtyR, dirtyC);
        if (s2 !== 'stuck') return s2;
      }
    }
  }
  return 'stuck';
}

// The row or column with the fewest unknown cells (> 0), and its first
// unknown cell. Null when the board is full.
function chooseBranch(puz, board) {
  const { w, h } = puz;
  let bestCell = -1;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (board[y * w + x] === UNK) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; bestCell = first; bestIsRow = true; bestIdx = y; }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (board[y * w + x] === UNK) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; bestCell = first; bestIsRow = false; bestIdx = x; }
  }
  return bestCell < 0 ? null : { cell: bestCell, count: bestCount, isRow: bestIsRow, idx: bestIdx };
}

// Depth-first search with probing at every node (small/medium boards only).
// Returns a solved board, or null when the budget runs out or no solution
// exists under the current assumptions.
function search(puz, board, work, withProbe) {
  let st = propagate(puz, board, work, null, null);
  if (work.n > work.limit) return null;
  if (st === 'contradiction') return null;
  if (st === 'solved') return board;
  if (withProbe) {
    st = probe(puz, board, work);
    if (work.n > work.limit) return null;
    if (st === 'contradiction') return null;
    if (st === 'solved') return board;
  }
  const branch = chooseBranch(puz, board);
  if (!branch) return null;
  const { w, h } = puz;
  let stillNeeded = 0;
  let stillUnk = 0;
  if (branch.isRow) {
    stillNeeded = puz.rowClues[branch.idx].reduce((a, b) => a + b, 0);
    for (let x = 0; x < w; x++) {
      const v = board[branch.idx * w + x];
      if (v === ON) stillNeeded--;
      else if (v === UNK) stillUnk++;
    }
  } else {
    stillNeeded = puz.colClues[branch.idx].reduce((a, b) => a + b, 0);
    for (let y = 0; y < h; y++) {
      const v = board[y * w + branch.idx];
      if (v === ON) stillNeeded--;
      else if (v === UNK) stillUnk++;
    }
  }
  // Try the likelier value first: fill when at least half the unknown cells
  // in this line still need filling.
  const order = stillNeeded * 2 >= stillUnk ? [ON, OFF] : [OFF, ON];
  for (const v of order) {
    if (work.n > work.limit) return null;
    const next = board.slice();
    next[branch.cell] = v;
    const found = search(puz, next, work, withProbe);
    if (found) return found;
    if (work.n > work.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Seeded annealer for large boards (row placements always satisfy the row
// clues; energy = sum over columns of a block-mismatch proxy). Deterministic:
// a fixed-seed PRNG, a fixed iteration count, and reheat cycles that restart
// from the best board seen. A lottery ticket for boards the exact search
// cannot finish; it never touches the exact solutions.
//
// Column proxy cost: for the column's runs, in order, |run length - clue
// length| (missing clue counts as 0), plus |number of runs - number of
// clues| plus the lengths of any unmatched clues. It is 0 exactly when the
// column satisfies its clue.
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function columnCost(col, clue) {
  let cost = 0;
  let bi = 0;
  let run = 0;
  let runs = 0;
  const k = clue.length;
  for (let i = 0; i <= col.length; i++) {
    const v = i < col.length ? col[i] : 0;
    if (v) run++;
    else if (run > 0) {
      cost += Math.abs(run - (bi < k ? clue[bi] : 0));
      bi++;
      runs++;
      run = 0;
    }
  }
  cost += Math.abs(runs - k);
  for (let j = bi; j < k; j++) cost += clue[j];
  return cost;
}

// Rebuild each row's block start positions from the current board.
function rebuildStarts(board, w, h, starts) {
  for (let y = 0; y < h; y++) {
    const st = [];
    let run = 0;
    for (let x = 0; x <= w; x++) {
      const v = x < w ? board[y * w + x] : 0;
      if (v) { if (run === 0) st.push(x); run++; }
      else run = 0;
    }
    starts[y] = st;
  }
}

// Random row placement: distribute the row's slack over the k+1 gaps.
function randomRowStarts(rand, clue, w) {
  const k = clue.length;
  const total = clue.reduce((a, b) => a + b, 0);
  const slack = w - total - (k > 0 ? k - 1 : 0);
  const gaps = new Array(k + 1).fill(0);
  for (let i = 0; i < slack; i++) gaps[(rand() * (k + 1)) | 0]++;
  const st = [];
  let pos = gaps[0];
  for (let j = 0; j < k; j++) { st.push(pos); pos += clue[j] + 1 + gaps[j + 1]; }
  return st;
}

function paintRow(board, w, y, clue, starts, value) {
  for (let j = 0; j < clue.length; j++) {
    for (let c = 0; c < clue[j]; c++) board[y * w + starts[j] + c] = value;
  }
}

// Anneal one puzzle. Returns a solved 0/1 board, or null.
function anneal(puz, seed, maxIter, cycles) {
  const { w, h, rowClues, colClues } = puz;
  const rand = mulberry32(seed);
  const starts = [];
  const board = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const st = randomRowStarts(rand, rowClues[y], w);
    starts.push(st);
    paintRow(board, w, y, rowClues[y], st, 1);
  }
  const colBuf = new Uint8Array(h);
  const colCosts = new Int32Array(w);
  let energy = 0;
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) colBuf[y] = board[y * w + x];
    colCosts[x] = columnCost(colBuf, colClues[x]);
    energy += colCosts[x];
  }
  if (energy === 0) return board;
  let best = energy;
  let bestBoard = board.slice();
  const savedRow = new Uint8Array(w);
  const perCycle = Math.max(1, Math.floor(maxIter / cycles));
  const T_HOT = 3.0;
  const T_COLD = 0.05;
  for (let cyc = 0; cyc < cycles; cyc++) {
    for (let it = 0; it < perCycle; it++) {
      if (energy === 0) break;
      const temp = T_HOT * Math.pow(T_COLD / T_HOT, it / perCycle);
      const y = (rand() * h) | 0;
      const clue = rowClues[y];
      const k = clue.length;
      if (k === 0) continue;
      const st = starts[y];
      for (let x = 0; x < w; x++) savedRow[x] = board[y * w + x];
      let changed = null;
      let nextStarts = null;
      const r = rand();
      if (r < 0.12) {
        // Whole-row re-randomisation (12%): clear ALL old blocks first,
        // then paint the new placement. (An earlier version cleared and
        // painted block by block, so a new block overlapping an old one got
        // erased by the next clear and the row stopped satisfying its clue.)
        nextStarts = randomRowStarts(rand, clue, w);
        paintRow(board, w, y, clue, st, 0);
        paintRow(board, w, y, clue, nextStarts, 1);
        changed = [];
        for (let x = 0; x < w; x++) if (board[y * w + x] !== savedRow[x]) changed.push(x);
        if (changed.length === 0) continue;
      } else if (r < 0.55) {
        // Single block, one step left or right (43%).
        const j = (rand() * k) | 0;
        const dir = rand() < 0.5 ? -1 : 1;
        const np = st[j] + dir;
        const lo = j === 0 ? 0 : st[j - 1] + clue[j - 1] + 1;
        const hi = j === k - 1 ? w - clue[j] : st[j + 1] - clue[j] - 1;
        if (np < lo || np > hi) continue;
        if (dir === 1) {
          board[y * w + st[j]] = 0;
          board[y * w + st[j] + clue[j]] = 1;
          changed = [st[j], st[j] + clue[j]];
        } else {
          board[y * w + st[j] + clue[j] - 1] = 0;
          board[y * w + st[j] - 1] = 1;
          changed = [st[j] + clue[j] - 1, st[j] - 1];
        }
        nextStarts = st.slice();
        nextStarts[j] = np;
      } else {
        // Single block, jump to a random legal position (45%).
        const j = (rand() * k) | 0;
        const lo = j === 0 ? 0 : st[j - 1] + clue[j - 1] + 1;
        const hi = j === k - 1 ? w - clue[j] : st[j + 1] - clue[j] - 1;
        if (hi <= lo) continue;
        const np = lo + ((rand() * (hi - lo + 1)) | 0);
        if (np === st[j]) continue;
        paintRow(board, w, y, [clue[j]], [st[j]], 0);
        paintRow(board, w, y, [clue[j]], [np], 1);
        changed = [];
        for (let x = 0; x < w; x++) if (board[y * w + x] !== savedRow[x]) changed.push(x);
        if (changed.length === 0) continue;
        nextStarts = st.slice();
        nextStarts[j] = np;
      }
      let delta = 0;
      const newCosts = new Int32Array(changed.length);
      for (let ci = 0; ci < changed.length; ci++) {
        const x = changed[ci];
        for (let yy = 0; yy < h; yy++) colBuf[yy] = board[yy * w + x];
        const nc = columnCost(colBuf, colClues[x]);
        newCosts[ci] = nc;
        delta += nc - colCosts[x];
      }
      if (delta <= 0 || rand() < Math.exp(-delta / temp)) {
        energy += delta;
        for (let ci = 0; ci < changed.length; ci++) colCosts[changed[ci]] = newCosts[ci];
        starts[y] = nextStarts;
        if (energy < best) { best = energy; bestBoard = board.slice(); }
      } else {
        for (let x = 0; x < w; x++) board[y * w + x] = savedRow[x];
      }
    }
    if (energy === 0) break;
    // Reheat from the best board seen so far.
    board.set(bestBoard);
    energy = best;
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) colBuf[y] = board[y * w + x];
      colCosts[x] = columnCost(colBuf, colClues[x]);
    }
    rebuildStarts(board, w, h, starts);
  }
  return best === 0 ? bestBoard : null;
}

// ---------------------------------------------------------------------------
// Puzzle parsing, output formatting, and the driver loop.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clueOf = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w, h,
    rowClues: lines.slice(1, 1 + h).map(clueOf),
    colClues: lines.slice(1 + h, 1 + h + w).map(clueOf),
  };
}

function renderBoard(puz, board, onValue) {
  const out = [];
  for (let y = 0; y < puz.h; y++) {
    let s = '';
    for (let x = 0; x < puz.w; x++) s += board[y * puz.w + x] === onValue ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

// Exact-work budget (counted line solves) by board size. Large boards get a
// deliberately small exact budget -- the exact search cannot finish them --
// and the annealer takes over instead.
function workBudget(puz) {
  const cells = puz.w * puz.h;
  if (cells <= 800) return 30000;
  if (cells <= 2500) return 400000;
  return 50000;
}

for (const id of readdirSync(IN_DIR).sort()) {
  const started = Date.now();
  const puz = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  const cells = puz.w * puz.h;
  const board = new Int8Array(cells);
  const work = { n: 0, limit: workBudget(puz) };
  const useProbe = cells <= 2500;
  const solved = search(puz, board, work, useProbe);
  let text;
  if (solved) {
    text = renderBoard(puz, solved, ON);
  } else if (cells > 2500) {
    // Large board: try the seeded annealer with a fixed iteration budget.
    // On failure fall back to the partially solved board.
    const g = anneal(puz, 12345 + puz.w * 1000 + puz.h, 600000, 4);
    text = g ? renderBoard(puz, g, 1) : renderBoard(puz, board, ON);
  } else {
    text = renderBoard(puz, board, ON);
  }
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`${id} ${puz.w}x${puz.h} work=${work.n}/${work.limit} solved=${!!solved} ${Date.now() - started}ms`);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), text);
}
