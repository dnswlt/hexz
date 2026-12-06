package hexz

import (
	"testing"
)

func TestParseMCTSConfig(t *testing.T) {
	cfg, err := ParseMCTSConfig("")
	if err != nil {
		t.Fatal(err)
	}
	if cfg != DefaultMCTSConfig() {
		t.Errorf("empty config: got %+v, want default %+v", cfg, DefaultMCTSConfig())
	}
	cfg, err = ParseMCTSConfig("baseline")
	if err != nil {
		t.Fatal(err)
	}
	if cfg != BaselineMCTSConfig() {
		t.Errorf("baseline config: got %+v, want %+v", cfg, BaselineMCTSConfig())
	}
	cfg, err = ParseMCTSConfig("baseline, uct=0.3,cf=true,maxnodes=1000")
	if err != nil {
		t.Fatal(err)
	}
	want := BaselineMCTSConfig()
	want.UctFactor = 0.3
	want.RolloutContestedFirst = true
	want.MaxTreeNodes = 1000
	if cfg != want {
		t.Errorf("got %+v, want %+v", cfg, want)
	}
	for _, bad := range []string{"uct", "foo=1", "uct=x", "cf=maybe", "uct=1,baseline"} {
		if _, err := ParseMCTSConfig(bad); err == nil {
			t.Errorf("ParseMCTSConfig(%q): expected error", bad)
		}
	}
}

func TestFastRolloutPlaysLegalGames(t *testing.T) {
	for _, cfgStr := range []string{"cf=false", "cf=true", "cf=false,rc=3,rv=1", "rf=1", "rf=2", "rf=3"} {
		cfg, err := ParseMCTSConfig(cfgStr)
		if err != nil {
			t.Fatal(err)
		}
		mcts := NewMCTSWithConfig(cfg)
		for i := 0; i < 200; i++ {
			ge := NewGameEngineFlagz()
			// playRollout panics on illegal moves.
			winner := mcts.playRollout(ge)
			if !ge.IsDone() {
				t.Fatalf("%s: game not done after rollout", cfgStr)
			}
			if winner != ge.Winner() {
				t.Errorf("%s: rollout winner %d != engine winner %d", cfgStr, winner, ge.Winner())
			}
			if ge.FreeCells != 0 && ge.FreeCells != mcts.ro.nFree {
				t.Errorf("%s: free cell tracking inconsistent: %d != %d", cfgStr, ge.FreeCells, mcts.ro.nFree)
			}
		}
	}
}

func TestMCTSMaxTreeNodes(t *testing.T) {
	cfg := DefaultMCTSConfig()
	cfg.MaxTreeNodes = 5000
	mcts := NewMCTSWithConfig(cfg)
	ge := NewGameEngineFlagz()
	_, stats := mcts.SuggestMove(ge, 0, 2000)
	if stats.Iterations != 2000 {
		t.Errorf("want 2000 iterations, got %d", stats.Iterations)
	}
	// The budget can be exceeded by at most one expansion (< 200 children).
	if stats.TreeSize > cfg.MaxTreeNodes+200 {
		t.Errorf("tree size %d exceeds node budget %d", stats.TreeSize, cfg.MaxTreeNodes)
	}
}
