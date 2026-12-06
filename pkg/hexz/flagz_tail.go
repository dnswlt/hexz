package hexz

// Separated-tail solver for Flagz. This is a Go port of cpp/flagz_tail.cc;
// see cpp/flagz_tail.md for the full correctness argument.
//
// Once both players have placed all their flags, the only way to gain score is
// through normal moves next to one's own cells. If the sets of cells each
// player could still possibly occupy (a conservative over-approximation) are
// disjoint, the players can no longer interact. The rest of the game then
// consists of two independent single-player score-maximization problems, which
// we solve exactly with memoized depth-first search and branch-and-bound.
// The winner is the sign of the difference of the maximum attainable scores.

import (
	"time"
)

const (
	tailMaxValue       = 5
	tailMaxGrassCells  = 5
	tailReachabilityMx = 100_000 // Max. causal paths before using the relaxed fallback.
)

type TailResolveStatus int

const (
	// The separated-tail test is only valid once flag placement is finished.
	TailFlagsRemaining TailResolveStatus = iota
	// Conservative reachability intersects, so the players may still interact.
	TailTerritoriesOverlap
	// At least one exact single-player solve exceeded its budget.
	TailSolveLimit
	// Both players' maximum attainable scores were computed.
	TailSolved
)

func (s TailResolveStatus) String() string {
	switch s {
	case TailFlagsRemaining:
		return "flags_remaining"
	case TailTerritoriesOverlap:
		return "territories_overlap"
	case TailSolveLimit:
		return "solve_limit"
	case TailSolved:
		return "solved"
	}
	return "unknown"
}

// TailResolution is the outcome of a separated-tail solve attempt.
type TailResolution struct {
	Status TailResolveStatus
	// Maximum attainable final score per player (only valid if Status == TailSolved).
	OptimalScore [2]int
	// A score-maximizing normal move (flat cell index) per player, or -1 if
	// the player has no move left.
	OptimalCell [2]int
	States      int
}

// Winner returns the winning player (1 or 2), or 0 for a draw.
// Only meaningful if r.Status == TailSolved.
func (r *TailResolution) Winner() int {
	switch {
	case r.OptimalScore[0] > r.OptimalScore[1]:
		return 1
	case r.OptimalScore[1] > r.OptimalScore[0]:
		return 2
	}
	return 0
}

type cellMask [2]uint64

func (m *cellMask) test(k int) bool { return m[k>>6]&(1<<(k&63)) != 0 }
func (m *cellMask) set(k int)       { m[k>>6] |= 1 << (k & 63) }
func (m *cellMask) clear(k int)     { m[k>>6] &^= 1 << (k & 63) }
func (m cellMask) intersects(o cellMask) bool {
	return m[0]&o[0] != 0 || m[1]&o[1] != 0
}
func (m cellMask) subsetOf(o cellMask) bool {
	return m[0]&o[0] == m[0] && m[1]&o[1] == m[1]
}

// Neighbors of each cell, as flat indices.
var (
	flatNeighbors    [numBoardCells][6]uint8
	numFlatNeighbors [numBoardCells]uint8
)

func flatIndex(r, c int) int { return 10*r - r/2 + c }

func init() {
	b := NewBoard()
	var ns [6]idx
	for k := 0; k < numBoardCells; k++ {
		n := b.neighbors(idx{int(flatRow[k]), int(flatCol[k])}, ns[:])
		for i := 0; i < n; i++ {
			flatNeighbors[k][i] = uint8(flatIndex(ns[i].r, ns[i].c))
		}
		numFlatNeighbors[k] = uint8(n)
	}
}

// tailPlayerPos is one player's view of the board, sufficient to generate all
// of that player's future normal moves.
type tailPlayerPos struct {
	blocked cellMask             // Occupied, or next to the player's own 5.
	next    [numBoardCells]uint8 // Value of a normal move on the cell, 0 if not playable.
	grass   [numBoardCells]uint8 // Value of uncaptured grass cells, 0 otherwise.
}

func tailPositionFromBoard(b *Board) (pos [2]tailPlayerPos, score [2]int) {
	for k := range b.FlatFields {
		f := &b.FlatFields[k]
		for p := 0; p < 2; p++ {
			pp := &pos[p]
			if f.Type == CellGrass {
				pp.grass[k] = uint8(f.Value)
			}
			if f.occupied() || f.NextVal[p] < 0 {
				pp.blocked.set(k)
			} else if f.NextVal[p] > 0 {
				pp.next[k] = uint8(f.NextVal[p])
			}
		}
	}
	score[0], score[1] = b.Score[0], b.Score[1]
	return
}

// relaxedReachable propagates (cell, value) possibilities while forgetting that
// a cell can be occupied only once. The result may contain impossible cells, but
// never misses a possible one.
func relaxedReachable(next *[numBoardCells]uint8, blocked *cellMask, grassValue func(k int) uint8) (reachable cellMask, maxVal [numBoardCells]uint8) {
	var seen [numBoardCells]uint8
	type cv struct{ cell, value uint8 }
	pending := make([]cv, 0, 128)
	for k := 0; k < numBoardCells; k++ {
		if next[k] != 0 {
			pending = append(pending, cv{uint8(k), next[k]})
		}
	}
	for len(pending) > 0 {
		cur := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		bit := uint8(1) << cur.value
		if seen[cur.cell]&bit != 0 {
			continue
		}
		seen[cur.cell] |= bit
		reachable.set(int(cur.cell))
		if cur.value > maxVal[cur.cell] {
			maxVal[cur.cell] = cur.value
		}
		for i := 0; i < int(numFlatNeighbors[cur.cell]); i++ {
			nb := int(flatNeighbors[cur.cell][i])
			if g := grassValue(nb); g != 0 && g <= cur.value {
				pending = append(pending, cv{uint8(nb), g})
			}
			if cur.value >= tailMaxValue || blocked.test(nb) {
				continue
			}
			v := cur.value + 1
			if next[nb] != 0 && next[nb] < v {
				v = next[nb]
			}
			pending = append(pending, cv{uint8(nb), v})
		}
	}
	return
}

// optimisticReachability computes the cells a player could possibly still occupy.
// Paths of value propagation may not reuse a cell. For every (cell, value) only
// non-dominated sets of used cells are retained. If the number of paths exceeds
// a limit, it falls back to relaxedReachable, which is a superset.
func optimisticReachability(pos *tailPlayerPos) cellMask {
	grass := func(k int) uint8 { return pos.grass[k] }
	var masks [numBoardCells * (tailMaxValue + 1)][]cellMask
	type pathState struct {
		used        cellMask
		cell, value uint8
	}
	pending := make([]pathState, 0, 1024)
	nPaths := 0
	add := func(cell int, value uint8, used cellMask) bool {
		cands := &masks[cell*(tailMaxValue+1)+int(value)]
		for _, e := range *cands {
			if e.subsetOf(used) {
				return true // Dominated.
			}
		}
		// Remove masks dominated by used.
		j := 0
		for _, e := range *cands {
			if !used.subsetOf(e) {
				(*cands)[j] = e
				j++
			}
		}
		*cands = append((*cands)[:j], used)
		pending = append(pending, pathState{used, uint8(cell), value})
		nPaths++
		return nPaths <= tailReachabilityMx
	}
	fallback := func() cellMask {
		r, _ := relaxedReachable(&pos.next, &pos.blocked, grass)
		return r
	}
	for k := 0; k < numBoardCells; k++ {
		if pos.next[k] == 0 {
			continue
		}
		var used cellMask
		used.set(k)
		if !add(k, pos.next[k], used) {
			return fallback()
		}
	}
	var reachable cellMask
	for len(pending) > 0 {
		cur := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		reachable.set(int(cur.cell))
		for i := 0; i < int(numFlatNeighbors[cur.cell]); i++ {
			nb := int(flatNeighbors[cur.cell][i])
			if cur.used.test(nb) {
				continue
			}
			used := cur.used
			used.set(nb)
			if g := pos.grass[nb]; g != 0 && g <= cur.value && !add(nb, g, used) {
				return fallback()
			}
			if cur.value >= tailMaxValue || pos.blocked.test(nb) {
				continue
			}
			v := cur.value + 1
			if pos.next[nb] != 0 && pos.next[nb] < v {
				v = pos.next[nb]
			}
			if !add(nb, v, used) {
				return fallback()
			}
		}
	}
	return reachable
}

// reachableComponents splits a cell set into connected components.
func reachableComponents(reachable cellMask) []cellMask {
	var visited cellMask
	var result []cellMask
	var stack [numBoardCells]uint8
	for seed := 0; seed < numBoardCells; seed++ {
		if !reachable.test(seed) || visited.test(seed) {
			continue
		}
		var comp cellMask
		n := 0
		stack[n] = uint8(seed)
		n++
		visited.set(seed)
		for n > 0 {
			n--
			k := int(stack[n])
			comp.set(k)
			for i := 0; i < int(numFlatNeighbors[k]); i++ {
				nb := int(flatNeighbors[k][i])
				if reachable.test(nb) && !visited.test(nb) {
					visited.set(nb)
					stack[n] = uint8(nb)
					n++
				}
			}
		}
		result = append(result, comp)
	}
	return result
}

// tailState fully describes one player's future normal moves. It is comparable
// and used directly as a map key.
type tailState struct {
	blocked        cellMask
	next           [numBoardCells]uint8
	remainingGrass uint8 // Bit i set: grass cell i is not captured yet.
}

type tailCacheEntry struct {
	best       int16 // -1: unknown
	upperBound int16 // -1: unknown
}

type tailSolver struct {
	initial    tailState
	grassIndex [numBoardCells]int8
	grassValue [tailMaxGrassCells]uint8
	nGrass     int
	valid      bool
	maxStates  int
	deadline   time.Time
	states     int
	cache      map[tailState]tailCacheEntry
}

func newTailSolver(pos *tailPlayerPos, maxStates int, deadline time.Time) *tailSolver {
	s := &tailSolver{
		valid:     true,
		maxStates: maxStates,
		deadline:  deadline,
		cache:     make(map[tailState]tailCacheEntry),
	}
	s.initial.blocked = pos.blocked
	s.initial.next = pos.next
	for k := range s.grassIndex {
		s.grassIndex[k] = -1
	}
	for k := 0; k < numBoardCells; k++ {
		if pos.grass[k] == 0 {
			continue
		}
		if s.nGrass == tailMaxGrassCells {
			s.valid = false
			continue
		}
		s.grassIndex[k] = int8(s.nGrass)
		s.grassValue[s.nGrass] = pos.grass[k]
		s.initial.remainingGrass |= 1 << s.nGrass
		s.nGrass++
	}
	return s
}

func (s *tailSolver) grass(st *tailState, k int) uint8 {
	i := s.grassIndex[k]
	if i < 0 || st.remainingGrass&(1<<i) == 0 {
		return 0
	}
	return s.grassValue[i]
}

// solve returns the maximum additional score and an optimal first cell (-1 if none).
func (s *tailSolver) solve(reachable cellMask) (score int, firstCell int, ok bool) {
	if !s.valid {
		return 0, -1, false
	}
	firstCell = -1
	for _, comp := range reachableComponents(reachable) {
		st := s.restrict(s.initial, comp)
		fc := -1
		v, ok := s.solveState(&st, &fc)
		if !ok {
			return 0, -1, false
		}
		score += v
		if firstCell < 0 && fc >= 0 {
			firstCell = fc
		}
	}
	return score, firstCell, true
}

func (s *tailSolver) restrict(st tailState, comp cellMask) tailState {
	for k := 0; k < numBoardCells; k++ {
		if comp.test(k) {
			continue
		}
		st.blocked.set(k)
		st.next[k] = 0
		if i := s.grassIndex[k]; i >= 0 {
			st.remainingGrass &^= 1 << i
		}
	}
	return st
}

func (s *tailSolver) budgetAvailable() bool {
	if s.states >= s.maxStates {
		return false
	}
	return s.states%256 != 0 || time.Now().Before(s.deadline)
}

// applyNormal plays a normal move on cell k and returns the score gained,
// including automatically captured grass cells.
func (s *tailSolver) applyNormal(st *tailState, k int) int {
	value := st.next[k]
	st.blocked.set(k)
	st.next[k] = 0
	nn := int(numFlatNeighbors[k])
	if value < tailMaxValue {
		v := value + 1
		for i := 0; i < nn; i++ {
			nb := int(flatNeighbors[k][i])
			if st.blocked.test(nb) {
				continue
			}
			if st.next[nb] == 0 || st.next[nb] > v {
				st.next[nb] = v
			}
		}
	} else {
		for i := 0; i < nn; i++ {
			nb := int(flatNeighbors[k][i])
			st.blocked.set(nb)
			st.next[nb] = 0
		}
	}
	gained := int(value)
	for i := 0; i < nn; i++ {
		nb := int(flatNeighbors[k][i])
		g := s.grass(st, nb)
		if g == 0 || g > value {
			continue
		}
		st.remainingGrass &^= 1 << s.grassIndex[nb]
		st.blocked.clear(nb)
		st.next[nb] = g
		gained += s.applyNormal(st, nb)
	}
	return gained
}

// upperBound is an admissible bound on the remaining score from st: the sum over
// cells of the largest value with which they might be reached.
func (s *tailSolver) upperBound(st *tailState) int {
	e, ok := s.cache[*st]
	if ok && e.upperBound >= 0 {
		return int(e.upperBound)
	}
	_, maxVal := relaxedReachable(&st.next, &st.blocked, func(k int) uint8 { return s.grass(st, k) })
	ub := 0
	for _, v := range maxVal {
		ub += int(v)
	}
	if !ok {
		e.best = -1
	}
	e.upperBound = int16(ub)
	s.cache[*st] = e
	return ub
}

type tailChild struct {
	st     tailState
	gained int
	cell   int
}

func (s *tailSolver) solveState(st *tailState, bestFirst *int) (int, bool) {
	if e, ok := s.cache[*st]; ok && e.best >= 0 {
		return int(e.best), true
	}
	if !s.budgetAvailable() {
		return 0, false
	}
	s.states++
	var children []tailChild
	for k := 0; k < numBoardCells; k++ {
		if st.next[k] == 0 {
			continue
		}
		c := tailChild{st: *st, cell: k}
		c.gained = s.applyNormal(&c.st, k)
		children = append(children, c)
	}
	if len(children) == 0 {
		s.setBest(st, 0)
		return 0, true
	}
	// High immediate gains first (ties: higher cell first, as in the C++ version).
	// Insertion sort: the number of children is small.
	for i := 1; i < len(children); i++ {
		for j := i; j > 0 && (children[j].gained > children[j-1].gained ||
			(children[j].gained == children[j-1].gained && children[j].cell > children[j-1].cell)); j-- {
			children[j], children[j-1] = children[j-1], children[j]
		}
	}
	best := 0
	ub := s.upperBound(st)
	for i := range children {
		c := &children[i]
		if c.gained+s.upperBound(&c.st) <= best {
			continue
		}
		rem, ok := s.solveState(&c.st, nil)
		if !ok {
			return 0, false
		}
		if cand := c.gained + rem; cand > best {
			best = cand
			if bestFirst != nil {
				*bestFirst = c.cell
			}
		}
		if best >= ub {
			break
		}
	}
	s.setBest(st, best)
	return best, true
}

func (s *tailSolver) setBest(st *tailState, best int) {
	e, ok := s.cache[*st]
	if !ok {
		e.upperBound = -1
	}
	e.best = int16(best)
	s.cache[*st] = e
}

// ResolveFlagzTail tries to solve a Flagz position exactly. It returns
// TailSolved only if both players have no flags left, their possible future
// territories are provably disjoint, and both exact solves finish within
// maxStates states and the given duration (each).
func ResolveFlagzTail(ge *GameEngineFlagz, maxStates int, maxDuration time.Duration) TailResolution {
	res := TailResolution{OptimalCell: [2]int{-1, -1}}
	b := ge.B
	if b.Resources[0].NumPieces[CellFlag] > 0 || b.Resources[1].NumPieces[CellFlag] > 0 {
		return res
	}
	if maxStates <= 0 || maxDuration <= 0 {
		res.Status = TailSolveLimit
		return res
	}
	pos, score := tailPositionFromBoard(b)
	r0 := optimisticReachability(&pos[0])
	r1 := optimisticReachability(&pos[1])
	if r0.intersects(r1) {
		res.Status = TailTerritoriesOverlap
		return res
	}
	reach := [2]cellMask{r0, r1}
	for p := 0; p < 2; p++ {
		s := newTailSolver(&pos[p], maxStates, time.Now().Add(maxDuration))
		add, cell, ok := s.solve(reach[p])
		res.States += s.states
		if !ok {
			res.Status = TailSolveLimit
			return res
		}
		res.OptimalScore[p] = score[p] + add
		res.OptimalCell[p] = cell
	}
	res.Status = TailSolved
	return res
}
