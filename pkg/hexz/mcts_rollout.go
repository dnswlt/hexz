package hexz

import (
	"math/rand/v2"
)

const numBoardCells = 105

// Flat index -> (row, col) lookup tables for the hexz board.
// Initialized as package-level variables (not in init()) so that they are
// ready before any init() function, e.g. the one building flatNeighbors.
var flatRow, flatCol = makeFlatRowCol()

func makeFlatRowCol() (rows, cols [numBoardCells]int8) {
	k := 0
	for r := 0; r < numBoardRows; r++ {
		for c := 0; c < numFieldsFirstRow-r%2; c++ {
			rows[k] = int8(r)
			cols[k] = int8(c)
			k++
		}
	}
	if k != numBoardCells {
		panic("unexpected number of board cells")
	}
	return
}

// rollout holds scratch state used to play out random games quickly.
// It tracks the set of free cells so that move generation does not need
// to scan the whole board on every move.
type rollout struct {
	free  [numBoardCells]uint8
	pos   [numBoardCells]int8 // Position of a cell in free, or -1.
	nFree int
	// Scratch buffers for weighted move selection.
	cand    [numBoardCells]uint8
	weights [numBoardCells]float64
}

func (ro *rollout) init(b *Board) {
	ro.nFree = 0
	for k := range b.FlatFields {
		if b.FlatFields[k].occupied() {
			ro.pos[k] = -1
			continue
		}
		ro.pos[k] = int8(ro.nFree)
		ro.free[ro.nFree] = uint8(k)
		ro.nFree++
	}
}

func (ro *rollout) remove(k int) {
	p := ro.pos[k]
	if p < 0 {
		return
	}
	last := ro.free[ro.nFree-1]
	ro.free[p] = last
	ro.pos[last] = p
	ro.pos[k] = -1
	ro.nFree--
}

// pickMove selects the next move for the rollout. It returns the flat cell index and cell type.
func (mcts *MCTS) pickRolloutMove(ge *GameEngineFlagz, ro *rollout) (int, CellType) {
	b := ge.B
	rng := mcts.rng
	pIdx := b.Turn - 1
	nMoves := ge.NormalMoves[pIdx]
	flagsLeft := b.Resources[pIdx].NumPieces[cellFlag] > 0
	fs := b.FlatFields
	cfg := &mcts.Config
	if ro.nFree > 0 && flagsLeft && (nMoves == 0 || rng.Float64()*float64(nMoves+1) < cfg.RolloutFlagProb) {
		return mcts.pickRolloutFlag(ge, ro), cellFlag
	}
	if cfg.RolloutContestedFirst {
		// Play a uniformly random contested cell (one the opponent could also play) if one exists.
		nc := 0
		for i := 0; i < ro.nFree; i++ {
			k := ro.free[i]
			if fs[k].NextVal[pIdx] > 0 && fs[k].NextVal[1-pIdx] > 0 {
				ro.cand[nc] = k
				nc++
			}
		}
		if nc > 0 {
			return int(ro.cand[rng.IntN(nc)]), cellNormal
		}
	}
	if cfg.RolloutValueWeight == 0 && (cfg.RolloutContestedWeight == 0 || cfg.RolloutContestedFirst) {
		// Uniformly random normal move.
		if nMoves*4 >= ro.nFree {
			// Rejection sampling is cheap if many free cells are available.
			for {
				k := int(ro.free[rng.IntN(ro.nFree)])
				if fs[k].NextVal[pIdx] > 0 {
					return k, cellNormal
				}
			}
		}
		n := rng.IntN(nMoves)
		for i := 0; i < ro.nFree; i++ {
			k := int(ro.free[i])
			if fs[k].NextVal[pIdx] > 0 {
				if n == 0 {
					return k, cellNormal
				}
				n--
			}
		}
		panic("pickRolloutMove: inconsistent number of normal moves")
	}
	// Weighted selection of normal moves.
	nc := 0
	total := 0.0
	for i := 0; i < ro.nFree; i++ {
		k := int(ro.free[i])
		f := &fs[k]
		v := f.NextVal[pIdx]
		if v <= 0 {
			continue
		}
		w := 1 + cfg.RolloutValueWeight*float64(v-1)
		if f.NextVal[1-pIdx] > 0 {
			// Contested cell: also playable for the opponent.
			w *= 1 + cfg.RolloutContestedWeight
		}
		ro.cand[nc] = uint8(k)
		total += w
		ro.weights[nc] = total
		nc++
	}
	x := rng.Float64() * total
	for i := 0; i < nc; i++ {
		if x < ro.weights[i] {
			return int(ro.cand[i]), cellNormal
		}
	}
	return int(ro.cand[nc-1]), cellNormal
}

// pickRolloutFlag selects a free cell on which to place a flag during a rollout.
func (mcts *MCTS) pickRolloutFlag(ge *GameEngineFlagz, ro *rollout) int {
	mode := mcts.Config.RolloutFlagMode
	if mode == 0 {
		return int(ro.free[mcts.rng.IntN(ro.nFree)])
	}
	fs := ge.B.FlatFields
	pIdx := ge.B.Turn - 1
	nc := 0
	for i := 0; i < ro.nFree; i++ {
		k := ro.free[i]
		mine, theirs := fs[k].NextVal[pIdx], fs[k].NextVal[1-pIdx]
		var ok bool
		switch mode {
		case 1: // Cells not (yet) playable by the current player.
			ok = mine <= 0
		case 2: // Cells playable by the opponent but not by the current player.
			ok = mine <= 0 && theirs > 0
		case 3: // Cells not reachable by either player.
			ok = mine == 0 && theirs == 0
		}
		if ok {
			ro.cand[nc] = k
			nc++
		}
	}
	if nc == 0 {
		return int(ro.free[mcts.rng.IntN(ro.nFree)])
	}
	return int(ro.cand[mcts.rng.IntN(nc)])
}

func (mcts *MCTS) playRollout(ge *GameEngineFlagz) (winner int) {
	ro := &mcts.ro
	ro.init(ge.B)
	b := ge.B
	for !ge.IsDone() {
		k, ct := mcts.pickRolloutMove(ge, ro)
		m := GameEngineMove{PlayerNum: b.Turn, Move: b.Move, Row: int(flatRow[k]), Col: int(flatCol[k]), CellType: ct}
		if err := ge.MakeMoveError(m); err != nil {
			panic("playRollout: invalid move: " + err.Error())
		}
		ro.remove(k)
	}
	return ge.Winner()
}

func newRNG() *rand.Rand {
	return rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
}
