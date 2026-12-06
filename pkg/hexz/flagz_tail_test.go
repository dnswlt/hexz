package hexz

import (
	"testing"
	"time"
)

func TestFlatNeighborsSymmetric(t *testing.T) {
	for k := 0; k < numBoardCells; k++ {
		for i := 0; i < int(numFlatNeighbors[k]); i++ {
			nb := int(flatNeighbors[k][i])
			found := false
			for j := 0; j < int(numFlatNeighbors[nb]); j++ {
				if int(flatNeighbors[nb][j]) == k {
					found = true
				}
			}
			if !found {
				t.Errorf("cell %d is a neighbor of %d, but not vice versa", nb, k)
			}
		}
		if flatIndex(int(flatRow[k]), int(flatCol[k])) != k {
			t.Errorf("flatIndex inconsistent for %d", k)
		}
	}
}

// playUntilSolved plays random (rollout policy) moves until the separated-tail
// solver succeeds or the game ends.
func playUntilSolved(t *testing.T, mcts *MCTS, ge *GameEngineFlagz) (TailResolution, bool) {
	t.Helper()
	ro := &mcts.ro
	ro.init(ge.B)
	for !ge.IsDone() {
		res := ResolveFlagzTail(ge, 1_000_000, 10*time.Second)
		if res.Status == TailSolved {
			return res, true
		}
		k, ct := mcts.pickRolloutMove(ge, ro)
		b := ge.B
		if err := ge.MakeMoveError(GameEngineMove{PlayerNum: b.Turn, Move: b.Move, Row: int(flatRow[k]), Col: int(flatCol[k]), CellType: ct}); err != nil {
			t.Fatal(err)
		}
		ro.remove(k)
	}
	return TailResolution{}, false
}

func TestFlagzTailSolverConsistentWithEngine(t *testing.T) {
	mcts := NewMCTSWithConfig(DefaultMCTSConfig())
	nSolved := 0
	nGames := 100
	if testing.Short() {
		nGames = 50
	}
	for i := 0; i < nGames; i++ {
		ge := NewGameEngineFlagz()
		res, ok := playUntilSolved(t, mcts, ge)
		if !ok {
			continue
		}
		nSolved++
		// 1. Random continuations never exceed the optimal scores.
		for j := 0; j < 5; j++ {
			g := ge.Clone()
			mcts.playRollout(g)
			for p := 0; p < 2; p++ {
				if g.B.Score[p] > res.OptimalScore[p] {
					t.Fatalf("game %d: P%d random continuation scored %d > optimal %d", i, p+1, g.B.Score[p], res.OptimalScore[p])
				}
			}
		}
		// 2. Optimal play by both players yields the predicted winner.
		g := ge.Clone()
		for !g.IsDone() {
			r := ResolveFlagzTail(g, 1_000_000, 10*time.Second)
			if r.Status != TailSolved {
				t.Fatalf("game %d: position no longer solved: %v", i, r.Status)
			}
			if r.Winner() != res.Winner() {
				t.Fatalf("game %d: predicted winner changed under optimal play: %d -> %d", i, res.Winner(), r.Winner())
			}
			p := g.B.Turn - 1
			k := r.OptimalCell[p]
			if k < 0 {
				t.Fatalf("game %d: no optimal move for player %d to move", i, p+1)
			}
			if err := g.MakeMoveError(GameEngineMove{PlayerNum: g.B.Turn, Move: g.B.Move, Row: int(flatRow[k]), Col: int(flatCol[k]), CellType: CellNormal}); err != nil {
				t.Fatalf("game %d: optimal move invalid: %v", i, err)
			}
		}
		if g.Winner() != res.Winner() {
			t.Fatalf("game %d: predicted winner %d (scores %v), actual %d (scores %v)", i, res.Winner(), res.OptimalScore, g.Winner(), g.B.Score)
		}
		// If the game ran to completion for both players, scores must be exactly optimal.
		if g.FreeCells == 0 || (g.NormalMoves[0] == 0 && g.NormalMoves[1] == 0) {
			if g.B.Score[0] != res.OptimalScore[0] || g.B.Score[1] != res.OptimalScore[1] {
				t.Errorf("game %d: optimal play scored %v, predicted %v", i, g.B.Score, res.OptimalScore)
			}
		}
	}
	if nSolved < nGames/4 {
		t.Errorf("only %d of %d games reached a solved tail", nSolved, nGames)
	}
	t.Logf("%d of %d games reached a solved tail", nSolved, nGames)
}

func TestFlagzTailFlagsRemaining(t *testing.T) {
	ge := NewGameEngineFlagz()
	if r := ResolveFlagzTail(ge, 1000, time.Second); r.Status != TailFlagsRemaining {
		t.Errorf("want flags_remaining, got %v", r.Status)
	}
}

func TestMCTSWithTailSolver(t *testing.T) {
	cfg := DefaultMCTSConfig()
	cfg.TailSolverRootStates = 100_000
	mcts := NewMCTSWithConfig(cfg)
	nSolvedRoot := 0
	for i := 0; i < 3; i++ {
		ge := NewGameEngineFlagz()
		for !ge.IsDone() {
			m, stats := mcts.SuggestMove(ge, 0, 1000)
			if stats.Solved {
				nSolvedRoot++
			}
			if err := ge.MakeMoveError(m); err != nil {
				t.Fatalf("invalid move %v: %v", m, err)
			}
		}
	}
	if nSolvedRoot == 0 {
		t.Error("tail solver never solved a root position")
	}
}
