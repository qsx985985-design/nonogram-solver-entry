// Nonogram solver: exact line solving (DP) + propagation + full probing +
// backtracking. Deterministic: all budgets are counted in work units, never
// by the wall clock; iteration orders are fixed, so two runs are
// byte-identical. No network, no clock reads, no environment reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic PRNG (mulberry32) for restart branch ordering. Fixed seeds
// only: two runs with the same input produce the same bytes.
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Work budgets, counted in line solves (never by the clock), tiered by the
// puzzle's larger side: the 40-50 tier is the swing tier — intersection
// probing cracks it — so it gets a generous budget; the 60-70 tier is
// probe-resistant and does not solve in-budget, so it gets a small bounded
// budget instead of eating the set's whole wall.
function tierBudget(maxSide, cells) {
  if (maxSide <= 30) return { workPerCell: 150, nodes: 2500, restarts: 4 };
  if (maxSide <= 55) return { workPerCell: 250, nodes: 4000, restarts: 4 };
  return { workPerCell: 60, nodes: 1200, restarts: 2 };
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const first = lines[0].trim().split(/\s+/);
  const width = Number(first[0]);
  const height = Number(first[1]);
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) {
    const s = (lines[1 + r] || '0').trim();
    rows.push(s === '0' || s === '' ? [] : s.split(/\s+/).map(Number));
  }
  for (let c = 0; c < width; c++) {
    const s = (lines[1 + height + c] || '0').trim();
    cols.push(s === '0' || s === '' ? [] : s.split(/\s+/).map(Number));
  }
  return { width, height, rows, cols };
}

// ---- line solving -------------------------------------------------------
// Solve one line in place. `line` is a Uint8Array of length n with values
// UNKNOWN/FILLED/EMPTY; `clue` is the block list. Returns 0 = contradiction,
// 1 = ok (possibly changed cells). Forced cells are written into `line`.
// Scratch buffers are reused across calls.
class LineSolver {
  constructor(maxN, maxK) {
    this.pref = new Uint8Array((maxK + 1) * (maxN + 1));
    this.suff = new Uint8Array((maxK + 1) * (maxN + 1));
    this.bad = new Uint8Array(maxN + 1); // prefix count of EMPTY cells
    this.dp = new Uint32Array((maxK + 1) * (maxN + 1));
    this.allow = new Uint16Array(maxK * (maxN + 1)); // allowed-start prefix sums per block
  }

  // Solve line of length n with clue blocks. Returns 0 contradiction, 1 ok.
  solve(line, n, clue) {
    const k = clue.length;
    const pref = this.pref;
    const suff = this.suff;
    const W = n + 1; // row stride
    // bad[i] = number of EMPTY cells in line[0..i)
    this.bad[0] = 0;
    for (let i = 0; i < n; i++) this.bad[i + 1] = this.bad[i] + (line[i] === EMPTY ? 1 : 0);
    const bad = this.bad;

    // pref[j*W + i]: first j blocks placeable in first i cells.
    pref[0] = 1;
    for (let i = 1; i <= n; i++) pref[i] = (line[i - 1] !== FILLED && pref[i - 1]) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      pref[base] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED && pref[base + i - 1]) v = 1;
        else if (c <= i && bad[i] - bad[i - c] === 0) {
          const s = i - c;
          if (s === 0) { if (pref[prev]) v = 1; }
          else if (line[s - 1] !== FILLED && pref[prev + s - 1]) v = 1;
        }
        pref[base + i] = v;
      }
    }
    if (!pref[k * W + n]) return 0;

    // suff[j*W + i]: blocks j..k-1 placeable in cells [i..n).
    const kBase = k * W;
    suff[kBase + n] = 1;
    for (let i = n - 1; i >= 0; i--) suff[kBase + i] = (line[i] !== FILLED && suff[kBase + i + 1]) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const c = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      suff[base + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED && suff[base + i + 1]) v = 1;
        else if (c <= n - i && bad[i + c] - bad[i] === 0) {
          const e = i + c;
          if (e === n) { if (suff[next + n]) v = 1; }
          else if (line[e] !== FILLED && suff[next + e + 1]) v = 1;
        }
        suff[base + i] = v;
      }
    }

    // Forced cells.
    // A cell can be empty iff some split of the blocks leaves it out.
    // A cell can be filled iff some block has an allowed start covering it;
    // allowed starts per block are prefix-summed for O(1) range queries.
    const allow = this.allow;
    const AW = n + 1;
    for (let b = 0; b < k; b++) {
      const c = clue[b];
      const base = b * AW;
      const pb = b * W;
      const sb = (b + 1) * W;
      let run = 0;
      allow[base] = 0;
      for (let s = 0; s <= n - c; s++) {
        let ok = 0;
        if (bad[s + c] - bad[s] === 0) {
          const beforeOk = s === 0 ? pref[pb] : (line[s - 1] !== FILLED && pref[pb + s - 1]);
          if (beforeOk) {
            const e = s + c;
            const afterOk = e === n ? suff[sb + n] : (line[e] !== FILLED && suff[sb + e + 1]);
            if (afterOk) ok = 1;
          }
        }
        run += ok;
        allow[base + s + 1] = run;
      }
      for (let s = n - c + 1; s <= n; s++) allow[base + s + 1] = run;
    }
    for (let p = 0; p < n; p++) {
      if (line[p] !== UNKNOWN) continue;
      // Can p be empty? exists j: first j blocks in [0,p), rest in [p+1,n).
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if (pref[j * W + p] && suff[j * W + p + 1]) { canEmpty = true; break; }
      }
      if (!canEmpty) { line[p] = FILLED; continue; }
      // Can p be filled? exists block b with an allowed start in
      // [p-c[b]+1, p].
      let canFill = false;
      for (let b = 0; b < k; b++) {
        const c = clue[b];
        const lo = p - c + 1 > 0 ? p - c + 1 : 0;
        let hi = p;
        if (hi > n - c) hi = n - c;
        if (lo <= hi && allow[b * AW + hi + 1] - allow[b * AW + lo] > 0) { canFill = true; break; }
      }
      if (!canFill) line[p] = EMPTY;
    }
    return 1;
  }

  // Count placements of the line, capped at cap. Returns 0 if none.
  count(line, n, clue, cap) {
    const k = clue.length;
    const W = n + 1;
    this.bad[0] = 0;
    for (let i = 0; i < n; i++) this.bad[i + 1] = this.bad[i] + (line[i] === EMPTY ? 1 : 0);
    const bad = this.bad;
    const dp = this.dp;
    dp[0] = 1;
    for (let i = 1; i <= n; i++) dp[i] = line[i - 1] !== FILLED ? dp[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const c = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= n; i++) {
        let v = line[i - 1] !== FILLED ? dp[base + i - 1] : 0;
        if (c <= i && bad[i] - bad[i - c] === 0) {
          const s = i - c;
          let ways = 0;
          if (s === 0) ways = dp[prev];
          else if (line[s - 1] !== FILLED) ways = dp[prev + s - 1];
          v += ways;
        }
        if (v > cap) v = cap;
        dp[base + i] = v;
      }
    }
    return dp[k * W + n];
  }

  // Enumerate placements of the line consistent with its known cells, up to
  // cap placements. Each placement is a Uint8Array of length n (FILLED/EMPTY).
  // Returns null if there are more than cap placements.
  enumerate(line, n, clue, cap) {
    const out = [];
    const cur = new Uint8Array(n).fill(EMPTY);
    const k = clue.length;
    const minTail = new Uint16Array(k + 1);
    for (let b = k - 1; b >= 0; b--) minTail[b] = minTail[b + 1] + clue[b] + 1;
    const rec = (b, pos) => {
      if (out.length > cap) return;
      if (b === k) {
        for (let i = pos; i < n; i++) if (line[i] === FILLED) return;
        out.push(cur.slice());
        return;
      }
      const c = clue[b];
      const last = n - c - (minTail[b + 1] - 1);
      for (let s = pos; s <= last; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + c; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        for (let i = s; i < s + c; i++) cur[i] = FILLED;
        rec(b + 1, s + c + 1);
        for (let i = s; i < s + c; i++) cur[i] = EMPTY;
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }
}

// ---- puzzle solver ------------------------------------------------------
class Puzzle {
  constructor(p) {
    this.W = p.width;
    this.H = p.height;
    this.rowClues = p.rows;
    this.colClues = p.cols;
    const maxN = Math.max(p.width, p.height);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxN, maxK);
    this.line = new Uint8Array(maxN);
    this.work = 0;
    const tier = tierBudget(Math.max(p.width, p.height), p.width * p.height);
    this.workLimit = tier.workPerCell * p.width * p.height;
    this.nodeCap = tier.nodes;
    this.maxRestarts = tier.restarts;
  }

  // Solve one line (row r if isRow, else column c) inside grid. Returns
  // 0 contradiction, 1 ok, 2 work budget exceeded. `changed` collects
  // indices of cells whose value changed (as flat indices).
  solveLine(grid, isRow, idx, changed) {
    if (this.work >= this.workLimit) return 2;
    this.work++;
    const { W, H } = this;
    const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
    const n = isRow ? W : H;
    const line = this.line;
    if (isRow) {
      for (let i = 0; i < n; i++) line[i] = grid[idx * W + i];
    } else {
      for (let i = 0; i < n; i++) line[i] = grid[i * W + idx];
    }
    // A fully known line cannot change: it was validated when its last
    // cell was set.
    let hasUnknown = false;
    for (let i = 0; i < n; i++) if (line[i] === UNKNOWN) { hasUnknown = true; break; }
    if (!hasUnknown) return 1;
    const rc = this.ls.solve(line, n, clue);
    if (rc === 0) return 0;
    if (isRow) {
      for (let i = 0; i < n; i++) {
        if (grid[idx * W + i] !== line[i]) {
          grid[idx * W + i] = line[i];
          changed.push(idx * W + i);
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        if (grid[i * W + idx] !== line[i]) {
          grid[i * W + idx] = line[i];
          changed.push(i * W + idx);
        }
      }
    }
    return 1;
  }

  // Propagate to a fixed point. `seeds` is the list of line ids to start
  // from (null = all lines; [] = none, grid already at a fixed point).
  // `changedOut`, when given, collects every cell the cascade changed.
  // Returns 0 contradiction, 1 ok, 2 budget.
  propagate(grid, seeds, changedOut) {
    const { W, H } = this;
    const inQ = new Uint8Array(W + H);
    const q = [];
    if (seeds === null) {
      for (let i = 0; i < W + H; i++) { q.push(i); inQ[i] = 1; }
    } else {
      for (const id of seeds) { if (!inQ[id]) { q.push(id); inQ[id] = 1; } }
    }
    let head = 0;
    const changed = [];
    while (head < q.length) {
      const id = q[head++];
      inQ[id] = 0;
      changed.length = 0;
      const rc = this.solveLine(grid, id < H, id < H ? id : id - H, changed);
      if (rc !== 1) return rc;
      if (changedOut) for (let t = 0; t < changed.length; t++) changedOut.push(changed[t]);
      for (let t = 0; t < changed.length; t++) {
        const cell = changed[t];
        const r = Math.floor(cell / W);
        const c = cell - r * W;
        // A line never gains information from its own change.
        if (r !== id && !inQ[r]) { q.push(r); inQ[r] = 1; }
        const cid = H + c;
        if (cid !== id && !inQ[cid]) { q.push(cid); inQ[cid] = 1; }
      }
    }
    return 1;
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // Read a line's current cells into this.line. Returns false when the
  // line has no unknown cells.
  readLine(grid, isRow, idx) {
    const { W, H } = this;
    const n = isRow ? W : H;
    const line = this.line;
    let hasUnknown = false;
    if (isRow) {
      for (let i = 0; i < n; i++) { line[i] = grid[idx * W + i]; if (line[i] === UNKNOWN) hasUnknown = true; }
    } else {
      for (let i = 0; i < n; i++) { line[i] = grid[i * W + idx]; if (line[i] === UNKNOWN) hasUnknown = true; }
    }
    return hasUnknown;
  }

  // Apply a placement to a line in grid; returns the flat indices of cells
  // that changed.
  applyPlacement(grid, isRow, idx, placement) {
    const { W, H } = this;
    const n = isRow ? W : H;
    const changed = [];
    if (isRow) {
      for (let i = 0; i < n; i++) {
        const cell = idx * W + i;
        if (grid[cell] !== placement[i]) { grid[cell] = placement[i]; changed.push(cell); }
      }
    } else {
      for (let i = 0; i < n; i++) {
        const cell = i * W + idx;
        if (grid[cell] !== placement[i]) { grid[cell] = placement[i]; changed.push(cell); }
      }
    }
    return changed;
  }

  // Line ids crossed by `cells`.
  seedsFor(cells) {
    const { W, H } = this;
    const seeds = [];
    for (const cell of cells) {
      const r = Math.floor(cell / W);
      seeds.push(r, H + (cell - r * W));
    }
    return seeds;
  }

  // Propagate after externally changing `cells`: seed with their crossing
  // lines. Returns 0 contradiction, 1 ok, 2 budget.
  propagateChanges(grid, cells) {
    return this.propagate(grid, this.seedsFor(cells));
  }

  // Try assuming grid[cell] = val, propagating on a copy. The rest of the
  // grid is already at a fixed point, so only the two crossing lines seed
  // the queue. `changedOut`, when given, collects the cascade's changed
  // cells. Returns 0 contradiction, 1 ok, 2 budget exceeded.
  tryAssume(grid, cell, val, out, changedOut) {
    out.set(grid);
    out[cell] = val;
    const r = Math.floor(cell / this.W);
    const c = cell - r * this.W;
    return this.propagate(out, [r, this.H + c], changedOut);
  }

  // Intersection probing: for every unknown cell, try it filled and empty.
  // A contradiction adopts the other trial wholesale; otherwise every cell
  // both trials agree on is forced and set. Passes repeat while they move
  // cells, but stop early when a pass fixes almost nothing (a
  // probe-resistant puzzle would burn the budget for nothing). Returns 0
  // contradiction, 1 ok (grid may be solved), 2 budget.
  probe(grid) {
    const n = grid.length;
    const trialA = new Uint8Array(n);
    const trialB = new Uint8Array(n);
    const chA = [];
    const chB = [];
    const fixed = [];
    for (let pass = 0; pass < 40; pass++) {
      const unknownsBefore = this.countUnknown(grid);
      let moved = false;
      for (let cell = 0; cell < n; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        chA.length = 0;
        const ra = this.tryAssume(grid, cell, FILLED, trialA, chA);
        if (ra === 2) return 2;
        if (ra === 1 && this.isSolved(trialA)) { grid.set(trialA); return 1; }
        chB.length = 0;
        const rb = this.tryAssume(grid, cell, EMPTY, trialB, chB);
        if (rb === 2) return 2;
        if (rb === 1 && this.isSolved(trialB)) { grid.set(trialB); return 1; }
        if (ra === 0 && rb === 0) return 0;
        if (ra === 0) {
          grid.set(trialB);
          moved = true;
          continue;
        }
        if (rb === 0) {
          grid.set(trialA);
          moved = true;
          continue;
        }
        // Intersection of the two trials over their changed cells.
        fixed.length = 0;
        for (let t = 0; t < chA.length; t++) {
          const i = chA[t];
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) fixed.push(i);
        }
        for (let t = 0; t < chB.length; t++) {
          const i = chB[t];
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) fixed.push(i);
        }
        if (fixed.length > 0) {
          for (const i of fixed) grid[i] = trialA[i];
          const rc = this.propagateChanges(grid, fixed);
          if (rc !== 1) return rc;
          moved = true;
        }
        if (this.work >= this.workLimit) return 2;
      }
      const fixedThisPass = unknownsBefore - this.countUnknown(grid);
      if (!moved) break;
      // A pass that fixes almost nothing means probing is spent here.
      if (fixedThisPass < 10 && fixedThisPass < unknownsBefore * 0.01) break;
    }
    return 1;
  }

  countUnknown(grid) {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  }

  // Pick the branch line: the line with the fewest unknown cells (a cheap
  // proxy for fewest placements; the placement count is only computed for
  // the chosen line). Returns {isRow, idx, count} or null.
  pickBranchLine(grid) {
    const { W, H } = this;
    let best = null;
    let bestU = Infinity;
    for (let r = 0; r < H; r++) {
      let u = 0;
      for (let i = 0; i < W; i++) if (grid[r * W + i] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; best = { isRow: true, idx: r, count: 0 }; if (u === 1) return best; }
    }
    for (let c = 0; c < W; c++) {
      let u = 0;
      for (let i = 0; i < H; i++) if (grid[i * W + c] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; best = { isRow: false, idx: c, count: 0 }; if (u === 1) return best; }
    }
    if (!best) return null;
    // Placement count of the chosen line only.
    const n = best.isRow ? W : H;
    const clue = best.isRow ? this.rowClues[best.idx] : this.colClues[best.idx];
    this.readLine(grid, best.isRow, best.idx);
    best.count = this.ls.count(this.line, n, clue, 65);
    return best;
  }

  // Pick a single branch cell (fallback when every line has many
  // placements): first unknown cell of the most constrained line.
  pickBranchCell(grid) {
    const line = this.pickBranchLine(grid);
    if (!line) return -1;
    const { W, H } = this;
    if (line.isRow) {
      for (let i = 0; i < W; i++) if (grid[line.idx * W + i] === UNKNOWN) return line.idx * W + i;
    } else {
      for (let i = 0; i < H; i++) if (grid[i * W + line.idx] === UNKNOWN) return i * W + line.idx;
    }
    return -1;
  }

  // Depth-first search with propagation. `seeds` are the lines to propagate
  // from ([] = grid already at a fixed point). Returns a solved grid, null
  // (subtree exhausted), 'budget' (work limit hit) or 'restart' (node cap).
  dfs(grid, seeds, depth) {
    this.nodes++;
    if (this.nodes > this.nodeCap) return 'restart';
    const rc = this.propagate(grid, seeds);
    if (rc === 0) return null;
    if (rc === 2) return 'budget';
    if (this.isSolved(grid)) return grid;
    const branch = this.pickBranchLine(grid);
    if (!branch) return null;
    if (branch.count <= 32) {
      const { isRow, idx } = branch;
      const n = isRow ? this.W : this.H;
      const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
      this.readLine(grid, isRow, idx);
      const placements = this.ls.enumerate(this.line, n, clue, 32);
      if (placements) {
        if (this.restart > 0) {
          const rng = makeRng((this.restart * 1000003) ^ (depth * 9176) ^ (idx * 131) ^ (isRow ? 7 : 13));
          for (let i = placements.length - 1; i > 0; i--) {
            const j = Math.floor(rng() * (i + 1));
            const tmp = placements[i]; placements[i] = placements[j]; placements[j] = tmp;
          }
        }
        for (const p of placements) {
          const next = grid.slice();
          const changed = this.applyPlacement(next, isRow, idx, p);
          const res = this.dfs(next, this.seedsFor(changed), depth + 1);
          if (res === 'budget' || res === 'restart') return res;
          if (res) return res;
          if (this.work >= this.workLimit) return 'budget';
        }
        return null;
      }
    }
    // Many placements: branch on one cell of the most constrained line.
    const cell = this.pickBranchCell(grid);
    if (cell < 0) return null;
    const r = Math.floor(cell / this.W);
    const c = cell - r * this.W;
    let values = [FILLED, EMPTY];
    if (this.restart > 0 && ((this.restart * 31 + depth * 7 + cell) & 1) === 1) values = [EMPTY, FILLED];
    for (const val of values) {
      const next = grid.slice();
      next[cell] = val;
      const res = this.dfs(next, [r, this.H + c], depth + 1);
      if (res === 'budget' || res === 'restart') return res;
      if (res) return res;
      if (this.work >= this.workLimit) return 'budget';
    }
    return null;
  }

  solve() {
    const grid = new Uint8Array(this.W * this.H);
    let rc = this.propagate(grid, null);
    if (rc === 0) return this.fallback();
    if (rc === 2) return this.fallbackFrom(grid);
    if (this.isSolved(grid)) return grid;
    const pr = this.probe(grid);
    if (pr === 0) return this.fallback();
    if (pr === 2) return this.fallbackFrom(grid);
    if (this.isSolved(grid)) return grid;
    // DFS with deterministic restarts: each restart reorders branches, so
    // a bad early guess does not trap the whole budget in one subtree.
    for (let r = 0; r < this.maxRestarts; r++) {
      this.restart = r;
      this.nodes = 0;
      const res = this.dfs(grid.slice(), [], 0);
      if (res && res !== 'budget' && res !== 'restart') return res;
      if (res === 'budget' || res === null) break;
    }
    return this.fallbackFrom(grid);
  }

  // Deterministic fallback: complete each row with its leftmost placement
  // consistent with the known cells (columns ignored). Always valid format.
  fallbackFrom(grid) {
    const { W, H } = this;
    const out = grid.slice();
    const line = this.line;
    for (let r = 0; r < H; r++) {
      for (let i = 0; i < W; i++) line[i] = out[r * W + i];
      const clue = this.rowClues[r];
      const placed = new Uint8Array(W).fill(EMPTY);
      let pos = 0;
      let ok = true;
      for (let b = 0; b < clue.length && ok; b++) {
        const c = clue[b];
        // First known FILLED cell at or after pos must be covered by this
        // block (or a later one, but leftmost means this one if possible).
        let f = -1;
        for (let i = pos; i < W; i++) if (line[i] === FILLED) { f = i; break; }
        const sMin = f < 0 ? pos : Math.max(pos, f - c + 1);
        const sMax = f < 0 ? W - c : Math.min(f, W - c);
        let s = -1;
        for (let cand = sMin; cand <= sMax; cand++) {
          let good = true;
          for (let i = cand; i < cand + c; i++) if (line[i] === EMPTY) { good = false; break; }
          if (good) { s = cand; break; }
        }
        if (s < 0) { ok = false; break; }
        for (let i = s; i < s + c; i++) placed[i] = FILLED;
        pos = s + c + 1;
      }
      if (ok) {
        for (let i = pos; i < W; i++) if (line[i] === FILLED) { ok = false; break; }
      }
      if (!ok) {
        // Give up on this row: keep known cells, unknowns empty.
        for (let i = 0; i < W; i++) out[r * W + i] = line[i] === FILLED ? FILLED : EMPTY;
      } else {
        for (let i = 0; i < W; i++) out[r * W + i] = placed[i];
      }
    }
    return out;
  }

  fallback() {
    return this.fallbackFrom(new Uint8Array(this.W * this.H));
  }
}

// ---- driver ----------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = new Puzzle(parsePuzzle(text));
  const grid = puzzle.solve();
  const { W, H } = puzzle;
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
