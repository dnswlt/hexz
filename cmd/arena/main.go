// Command arena plays paired games between two configurations of the Go MCTS
// CPU player and reports their relative strength.
//
// Each pair of games starts from the same random initial board, with the
// players swapping sides for the second game, which removes most of the
// variance introduced by the board layout and the first-move advantage.
package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"runtime"
	"sync"
	"time"

	"github.com/dnswlt/hexz/pkg/hexz"
)

var (
	pairs       = flag.Int("pairs", 100, "Number of game pairs to play")
	parallelism = flag.Int("parallel", runtime.NumCPU()-2, "Number of games to play in parallel")
	iterA       = flag.Int("iter_a", 20000, "MCTS iterations per move for player A (<= 0: use think time)")
	iterB       = flag.Int("iter_b", 20000, "MCTS iterations per move for player B (<= 0: use think time)")
	timeA       = flag.Duration("time_a", 0, "Think time per move for player A (used if iter_a <= 0)")
	timeB       = flag.Duration("time_b", 0, "Think time per move for player B (used if iter_b <= 0)")
	cfgA        = flag.String("a", "", "Config of player A, e.g. \"uct=0.7,rollout=greedy\". Empty means default.")
	cfgB        = flag.String("b", "baseline", "Config of player B. \"baseline\" is the legacy engine.")
	verbose     = flag.Bool("v", false, "Print each game result")
)

type result struct {
	pair     int
	aIsP1    bool
	winner   int // 0 = draw
	score    [2]int
	movesA   int
	itersA   int64
	movesB   int
	itersB   int64
	elapsedA time.Duration
	elapsedB time.Duration
}

func playGame(pair int, initial *hexz.GameEngineFlagz, aIsP1 bool) result {
	ge := initial.Clone()
	ca, err := hexz.ParseMCTSConfig(*cfgA)
	if err != nil {
		log.Fatal(err)
	}
	cb, err := hexz.ParseMCTSConfig(*cfgB)
	if err != nil {
		log.Fatal(err)
	}
	a := hexz.NewMCTSWithConfig(ca)
	b := hexz.NewMCTSWithConfig(cb)
	res := result{pair: pair, aIsP1: aIsP1}
	for !ge.IsDone() {
		turn := ge.Board().Turn
		isA := (turn == 1) == aIsP1
		var mv hexz.GameEngineMove
		var stats *hexz.MCTSStats
		if isA {
			mv, stats = a.SuggestMove(ge, *timeA, *iterA)
			res.movesA++
			res.itersA += int64(stats.Iterations)
			res.elapsedA += stats.Elapsed
		} else {
			mv, stats = b.SuggestMove(ge, *timeB, *iterB)
			res.movesB++
			res.itersB += int64(stats.Iterations)
			res.elapsedB += stats.Elapsed
		}
		if err := ge.MakeMoveError(mv); err != nil {
			log.Fatalf("invalid move %v: %v", mv, err)
		}
	}
	res.winner = ge.Winner()
	copy(res.score[:], ge.Board().Score)
	return res
}

func main() {
	flag.Parse()
	// Validate configs early.
	for _, c := range []string{*cfgA, *cfgB} {
		if _, err := hexz.ParseMCTSConfig(c); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	if *parallelism < 1 {
		*parallelism = 1
	}
	type job struct {
		pair    int
		initial *hexz.GameEngineFlagz
		aIsP1   bool
	}
	jobs := make(chan job)
	results := make(chan result)
	var wg sync.WaitGroup
	for i := 0; i < *parallelism; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				results <- playGame(j.pair, j.initial, j.aIsP1)
			}
		}()
	}
	go func() {
		for p := 0; p < *pairs; p++ {
			initial := hexz.NewGameEngineFlagz()
			jobs <- job{p, initial, true}
			jobs <- job{p, initial, false}
		}
		close(jobs)
	}()
	go func() {
		wg.Wait()
		close(results)
	}()

	started := time.Now()
	var winsA, winsB, draws int
	var winsAasP1, gamesAasP1, winsBasP1, gamesBasP1 int
	pairScores := map[int][]float64{}
	var itersA, itersB int64
	var movesA, movesB int
	var elapsedA, elapsedB time.Duration
	n := 0
	for r := range results {
		n++
		sA := 0.5
		switch {
		case r.winner == 0:
			draws++
		case (r.winner == 1) == r.aIsP1:
			winsA++
			sA = 1
		default:
			winsB++
			sA = 0
		}
		if r.aIsP1 {
			gamesAasP1++
			if sA == 1 {
				winsAasP1++
			}
		} else {
			gamesBasP1++
			if sA == 0 {
				winsBasP1++
			}
		}
		pairScores[r.pair] = append(pairScores[r.pair], sA)
		itersA += r.itersA
		itersB += r.itersB
		movesA += r.movesA
		movesB += r.movesB
		elapsedA += r.elapsedA
		elapsedB += r.elapsedB
		if *verbose {
			fmt.Printf("pair %d aIsP1=%v winner=%d score=%v\n", r.pair, r.aIsP1, r.winner, r.score)
		}
		if n%20 == 0 {
			fmt.Fprintf(os.Stderr, "  %d games: A %d - B %d (draws %d) [%v]\n", n, winsA, winsB, draws, time.Since(started).Round(time.Second))
		}
	}
	// Paired statistics: mean score of A per completed pair.
	var ps []float64
	for _, s := range pairScores {
		if len(s) == 2 {
			ps = append(ps, (s[0]+s[1])/2)
		}
	}
	mean, se := meanSE(ps)
	score := (float64(winsA) + 0.5*float64(draws)) / float64(n)
	fmt.Printf("A=%q (iter=%d time=%v) vs B=%q (iter=%d time=%v)\n", *cfgA, *iterA, *timeA, *cfgB, *iterB, *timeB)
	fmt.Printf("games=%d  A wins=%d  B wins=%d  draws=%d  A score=%.3f\n", n, winsA, winsB, draws, score)
	fmt.Printf("paired: mean=%.3f  95%% CI=[%.3f, %.3f]  Elo(A-B)=%+.0f [%+.0f, %+.0f]\n",
		mean, mean-1.96*se, mean+1.96*se, elo(mean), elo(mean-1.96*se), elo(mean+1.96*se))
	fmt.Printf("A as P1: %d/%d wins; B as P1: %d/%d wins\n", winsAasP1, gamesAasP1, winsBasP1, gamesBasP1)
	if movesA > 0 && movesB > 0 {
		fmt.Printf("avg iters/move: A=%.0f B=%.0f; avg ms/move: A=%.1f B=%.1f\n",
			float64(itersA)/float64(movesA), float64(itersB)/float64(movesB),
			float64(elapsedA.Milliseconds())/float64(movesA), float64(elapsedB.Milliseconds())/float64(movesB))
	}
	fmt.Printf("elapsed: %v\n", time.Since(started).Round(time.Second))
}

func meanSE(xs []float64) (float64, float64) {
	if len(xs) == 0 {
		return math.NaN(), math.NaN()
	}
	var sum float64
	for _, x := range xs {
		sum += x
	}
	m := sum / float64(len(xs))
	var v float64
	for _, x := range xs {
		v += (x - m) * (x - m)
	}
	if len(xs) > 1 {
		v /= float64(len(xs) - 1)
	}
	return m, math.Sqrt(v / float64(len(xs)))
}

func elo(p float64) float64 {
	p = math.Min(math.Max(p, 0.001), 0.999)
	return -400 * math.Log10(1/p-1)
}
