# Go MCTS CPU player: tuning log

This documents improvements to the Go MCTS engine (`pkg/hexz/mcts*.go`) that
powers the WASM player in the browser (`cmd/wasm`), the embedded CPU player of
the game server, and the standalone CPU server (`cmd/cpu`). The ML engine is
out of scope here; see `TUNING.md` for that.

## Measuring strength: `cmd/arena`

`cmd/arena` plays two engine configurations against each other. Every pair of
games starts from the same random board, with sides swapped for the second game,
which removes most variance from board layout and first-move advantage. Games run
in parallel. The tool reports wins/draws, the mean paired score with a 95%
confidence interval, and the equivalent Elo difference.

```bash
go build -o /tmp/arena ./cmd/arena
# Fixed iteration budget (insensitive to machine load):
/tmp/arena -pairs 100 -iter_a 20000 -iter_b 20000 -a "uct=0.6" -b ""
# Equal think time (accounts for per-iteration cost):
/tmp/arena -pairs 60 -iter_a 0 -iter_b 0 -time_a 1s -time_b 1s -a "" -b baseline
```

Configurations are comma-separated `key=value` lists parsed by
`hexz.ParseMCTSConfig` (`pkg/hexz/mcts_config.go`). The empty string is the new
default configuration; `baseline` is the original engine, and keys may be added
to either, e.g. `baseline,uct=0.5`.

| Key | Meaning | Default | Baseline |
|---|---|---|---|
| `uct` | UCT exploration factor | 0.5 | 1.0 |
| `fpu` | Value assumed for unvisited children | 0.5 | 0.5 (fixed) |
| `fast` | Fast rollout implementation | true | false |
| `cf` | Rollouts play contested cells first | true | false |
| `maxnodes` | Tree node budget; after that leaves are not expanded | 2,000,000 | unlimited |
| `rc`, `rv` | Weighted rollout policy (contested / value weight) | 0 | 0 |
| `rf`, `rfp` | Rollout flag placement mode / flag probability factor | 0 / 1.0 | 0 / 1.0 |
| `expand` | Visits before a leaf is expanded | 0 | 0 |
| `tailroot` | State budget of the exact endgame solver at the root (0 = off) | 200,000 | 0 |

Rough sense of scale: 4× the iterations was worth about +90 Elo for the baseline
engine (20k vs 80k iterations), and +124 Elo for the new engine (2s vs 0.5s).

## Results

The default is 200 games (100 pairs) at 20k iterations per move, unless stated
otherwise. Elo is A relative to B, with the 95% interval in brackets.

### 1. Fast rollouts: about 2× iterations per second, same play

Profiling showed about 58% of the time in `RandomMove`, which scans the whole board
on every rollout move, plus about 12% in GC. The new rollout (`mcts_rollout.go`)
keeps a list of free cells, samples normal moves by rejection sampling or
by scanning only that list, and uses a per-search PCG generator instead of
`xrand` (a fresh `maphash` seed per call). The move distribution is unchanged.

- `BenchmarkMCTSRun`: 19.6µs → 9.2µs per iteration.
- Equal iterations, fast vs legacy: 50.2% (+1 [−39, +41]), as expected.

### 2. UCT exploration factor: 1.0 → 0.5

Against the baseline at equal iterations:

| uct | Elo vs 1.0 |
|---|---|
| 0.1 | −326 |
| 0.2 | −30 |
| 0.35 | +91 [+47, +137] |
| 0.6 | +30 |
| 1.5 | −61 |

Retuned with contested-first rollouts (vs 0.4): 0.25 is −91 and 0.6 is +3. The
optimum is flat between 0.4 and 0.6, so 0.5 is used.

### 3. Contested-first rollouts: the biggest single gain

A *contested* cell is a free cell that both players could play as a normal move
(`NextVal > 0` for both). Biasing rollouts toward contested cells makes
playouts fight over the frontier the way real games do, rather than filling
territory at random.

| A | B | Elo(A−B) |
|---|---|---|
| contested weight 3 | uniform | +203 [+151, +264] |
| contested weight 10 | weight 3 | +100 |
| contested weight 40 | weight 3 | +263 [+210, +331] |
| contested weight 150 | weight 40 | +26 (n.s.) |
| contested weight 1000 | weight 40 | +33 (n.s.) |
| strict priority (`cf=true`) | weight 1000 | +0 |

Strict priority uses integer arithmetic only and is the default. It costs about 1.5×
per iteration compared with uniform fast rollouts. That is far outweighed by the gain.

Variants that did **not** help (vs `cf=true`):

| Variant | Elo |
|---|---|
| Value-weighted normal moves (`rv=1`, `rv=-0.15`, without cf) | −7, −49 |
| Prioritize only contested cells where own value ≤ opponent's | −241 |
| Prioritize only contested cells where the opponent's value ≥ 3 | −196 |
| Flags only on cells not playable by the mover (`rf=1`) | +24 (n.s.) |
| Flags only on cells playable only by the opponent (`rf=2`) | +5 (n.s.) |
| Flags only on cells reachable by neither (`rf=3`) | −12 (n.s.) |
| Flag probability ×0.5 / ×2 | −10 / +12 (n.s.) |

### 4. Other search parameters

| Variant | Elo | Verdict |
|---|---|---|
| Expand leaves only after 2 visits | −54 [−103, −7] | rejected |
| Expand leaves only after 8 visits | −33 (n.s.) | rejected |
| FPU 0.4 (vs 0.5) | +12 (n.s.) | keep 0.5 |
| FPU 0.3 (vs 0.5) | −45 [−88, −4] | rejected |

### 5. Memory: node budget

Every expansion allocates the full child array, about 45 bytes per node. With the
faster engine, a 3s move allocated up to 770 MiB natively for the opening move
and 200–450 MiB for most of the game. That is a risk in the browser, especially
on phones. `MaxTreeNodes` stops expanding once the budget is reached, and the
search continues with rollouts from existing leaves.

- 2M-node budget (about 90 MiB) vs unlimited at 1s/move: −6 [−55, +44], no measurable
  cost. It is now the default.

### 6. Combined result: equal time

New default vs baseline, 1s per move, 120 games:

**112 wins, 7 losses, 1 draw. Score 0.938 [0.890, 0.985], about +470 Elo.**

The new engine ran about 2× the iterations of the baseline in the same time (507k
vs 256k per move on average).

### 7. Multi-threaded search (dropped)

An experiment with root parallelization (N independent trees, root statistics
summed) gave no measurable gain at 0.5s per move: 4 workers sharing the node
budget scored +17 [−44, +80], and with 2M nodes each +3 [−59, +66], despite about
3.5× the iterations. A single thread with 4× the time gained +124 [+61, +195], so
the benefit comes from deeper single trees. The code was removed. The engine is
tuned for one thread, which is what runs in the browser.

### 8. Endgame solver (separated tails)

`pkg/hexz/flagz_tail.go` is a Go port of the C++ separated-tail solver
(`cpp/flagz_tail.md`). Once both players have placed all flags and a conservative
reachability analysis proves their future territories are disjoint, it computes
each player's maximum attainable score exactly. The tests check it against the
engine on several hundred random endgames. It never under-predicts a score, and
optimal play always produces the predicted winner.

For the in-tree experiments, a winner-only variant was used. It
compares a greedy lower bound with the relaxed upper bound of both players and
falls back to exact search only if the bounds overlap. It is about 9× faster
(23µs vs 199µs per attempt on typical positions).

| Variant (1s/move; the `tailtree`/`tailmin` options have since been removed) | Elo |
|---|---|
| Root solver (`tailroot=200000`) vs default | −16 [−62, +30] |
| + in-tree, exact solver on every new leaf (`tailtree=500`) vs root only | −184 [−239, −136] |
| + in-tree, winner-only, after 16 visits (`tailmin=16`) vs root only | −5 [−46, +36] |
| + in-tree, winner-only, after 4 visits (`tailmin=4`) vs root only | −17 [−64, +29] |

The first in-tree version lost badly because almost every new leaf tried a solve
that failed, which cut the iteration rate 2–60×. Gating on visit count and using
the bounds fixed that cost, but the solver still shows **no strength gain**. Once
territories are separated, the game is effectively decided, and MCTS already
plays those tails well enough. Games are decided earlier, in the fight over the
frontier.

The root solver does reply instantly to solved endgame positions. Average think
time dropped from 1000 ms to about 750 ms per move, and late-game moves are
provably score-maximizing.

**Decision:** the root solver is enabled by default (`TailSolverRootStates =
200,000`). Its time budget is min(think time / 4, 1s). If the solve fails, the
remaining time goes to MCTS. In-tree solving was removed. It added complexity to
the search loop for no measurable gain.

## Where the defaults are used

`DefaultMCTSConfig()` is used by:
- the WASM player (`cmd/wasm/main.go`, 3s think time set in `resources/js/wasmworker.js`),
- `LocalCPUPlayer` (embedded CPU player in the server),
- `MoveSuggesterServer` (`cmd/cpu`).

`NewMCTS()` still returns the legacy engine for existing tools and tests.
The WASM bundle must be rebuilt with `scripts/build_wasm.sh` to ship the change.

## Ideas not yet pursued

- Score-aware reward: a small score-margin term so the engine keeps maximizing
  its margin when the result looks decided. This matters more against humans than
  in engine-vs-engine arenas.
- Stopping early when the best move can no longer be overtaken, and skipping the
  search entirely for single-move positions (shorter waits for players).
