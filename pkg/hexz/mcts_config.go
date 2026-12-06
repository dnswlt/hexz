package hexz

import (
	"fmt"
	"strconv"
	"strings"
)

// MCTSConfig controls the search behaviour of the Go MCTS CPU player.
type MCTSConfig struct {
	// Weight of the exploration term in UCT.
	UctFactor float64
	// First-play urgency: the value (in [0, 1]) assumed for unvisited children
	// (only used with FastRollout; the legacy engine uses 0.5).
	Fpu float64
	// Use the fast rollout implementation (with a per-search PRNG).
	FastRollout bool
	// Rollout policy weights for normal moves (only used with FastRollout):
	// w = (1 + RolloutValueWeight*(value-1)) * (1 + RolloutContestedWeight if contested).
	RolloutValueWeight     float64
	RolloutContestedWeight float64
	// If true, rollouts always play a contested normal move (one the opponent could also play) if available.
	RolloutContestedFirst bool
	// Where rollouts place flags: 0=any free cell, 1=cells not playable by the player,
	// 2=cells playable only by the opponent, 3=cells not reachable by either player.
	RolloutFlagMode int
	// Multiplier for the probability 1/(n+1) of placing a flag in a rollout (n = number of normal moves).
	RolloutFlagProb float64
	// A leaf node is only expanded once it has been visited this many times.
	// Before that, rollouts start directly from the leaf. Values <= 1 expand on first visit.
	ExpandThreshold int
	// Maximum number of tree nodes. Once reached, leaves are no longer expanded,
	// but the search continues with rollouts from existing leaves. <= 0 means unlimited.
	MaxTreeNodes int
	// State budget of the exact separated-tail solver at the root (see flagz_tail.go).
	// If the position is solved, the solver's move is played without MCTS. 0 disables it.
	TailSolverRootStates int
}

// BaselineMCTSConfig returns the configuration of the original (legacy) engine.
func BaselineMCTSConfig() MCTSConfig {
	return MCTSConfig{
		UctFactor:       1.0,
		Fpu:             0.5,
		RolloutFlagProb: 1.0,
	}
}

// DefaultMCTSConfig returns the configuration used by the CPU players.
// The values were determined in paired arena matches (see cmd/arena).
func DefaultMCTSConfig() MCTSConfig {
	cfg := BaselineMCTSConfig()
	cfg.FastRollout = true
	cfg.UctFactor = 0.5
	cfg.RolloutContestedFirst = true
	// ~90 MiB of tree nodes. Keeps memory bounded, in particular in the browser (WASM),
	// without a measurable loss in playing strength.
	cfg.MaxTreeNodes = 2_000_000
	// Play solved endgames instantly and with exact, score-maximizing moves.
	cfg.TailSolverRootStates = 200_000
	return cfg
}

// ParseMCTSConfig parses a comma-separated list of key=value pairs into a config.
// The empty string yields DefaultMCTSConfig(). A leading "baseline" element starts
// from BaselineMCTSConfig() instead, e.g. "baseline,uct=0.5".
func ParseMCTSConfig(s string) (MCTSConfig, error) {
	cfg := DefaultMCTSConfig()
	s = strings.TrimSpace(s)
	if s == "" {
		return cfg, nil
	}
	for i, kv := range strings.Split(s, ",") {
		kv = strings.TrimSpace(kv)
		if kv == "baseline" && i == 0 {
			cfg = BaselineMCTSConfig()
			continue
		}
		if kv == "default" && i == 0 {
			continue
		}
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			return cfg, fmt.Errorf("invalid config element %q", kv)
		}
		var err error
		parseF := func(dst *float64) { *dst, err = strconv.ParseFloat(v, 64) }
		parseB := func(dst *bool) { *dst, err = strconv.ParseBool(v) }
		parseI := func(dst *int) { *dst, err = strconv.Atoi(v) }
		switch k {
		case "uct":
			parseF(&cfg.UctFactor)
		case "fpu":
			parseF(&cfg.Fpu)
		case "fast":
			parseB(&cfg.FastRollout)
		case "rv":
			parseF(&cfg.RolloutValueWeight)
		case "rc":
			parseF(&cfg.RolloutContestedWeight)
		case "cf":
			parseB(&cfg.RolloutContestedFirst)
		case "maxnodes":
			parseI(&cfg.MaxTreeNodes)
		case "tailroot":
			parseI(&cfg.TailSolverRootStates)
		case "expand":
			parseI(&cfg.ExpandThreshold)
		case "rf":
			parseI(&cfg.RolloutFlagMode)
		case "rfp":
			parseF(&cfg.RolloutFlagProb)
		default:
			return cfg, fmt.Errorf("unknown config key %q", k)
		}
		if err != nil {
			return cfg, fmt.Errorf("invalid value for %q: %w", k, err)
		}
	}
	return cfg, nil
}
