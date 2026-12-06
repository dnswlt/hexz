package hexzserver

import (
	"path"
	"testing"
	"time"

	"github.com/dnswlt/hexz/pkg/hexz"
)

func TestExportSVG(t *testing.T) {
	// Play a few moves and export the SVG.
	// Set dir to sth non-temp to view an output in a browser.
	dir := t.TempDir()
	flagz := hexz.NewGameEngineFlagz()
	for i := 0; i < 10; i++ {
		m, err := flagz.RandomMove()
		if err != nil {
			t.Fatal(err)
		}
		if !flagz.MakeMove(m) {
			t.Fatal("Cannot make move")
		}
	}
	if err := ExportSVG(path.Join(dir, "test_svg.html"), []*hexz.Board{flagz.B}, []string{"Test SVG"}); err != nil {
		t.Fatal(err)
	}
}

func TestConvertHexColor(t *testing.T) {
	tests := []struct {
		name    string
		col1    string
		col2    string
		scale   float64
		want    string
		wantErr bool
	}{
		{"middle_gray", "#000000", "#ffffff", 0.5, "#808080", false},
		{"varied", "#123456", "#abcdef", 0.3, "#406284", false},
		{"equal", "#abcdef", "#abcdef", 0.5, "#abcdef", false},
		{"equal0", "#abcdef", "#abcdef", 0.0, "#abcdef", false},
		{"equal1", "#abcdef", "#abcdef", 1.0, "#abcdef", false},
		{"invalid_scale", "#abcdef", "#abcdff", 3.0, "", true},
		{"negative", "#808080", "#efefef", -0.1, "#757575", false},
		{"wrong_input", "rgb(123, 123, 123)", "abcdef", 0, "", true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := ScaleRGB(test.col1, test.col2, test.scale)
			if err == nil && test.wantErr {
				t.Error("Wanted error, but got none")
			}
			if err != nil && !test.wantErr {
				t.Error(err)
			}
			if got != test.want && !test.wantErr {
				t.Errorf("Got color %s, want: %s", got, test.want)
			}
		})
	}
}

func TestMCTSLosingBoardWithHighQ(t *testing.T) {
	// This test writes examples of winning and losing boards to a file.
	// The idea is to see if hexz can really still result in a loss
	// even if the MCTS is very sure it will win.
	//
	// Comment out the next line to actually run this (long) test.
	t.Skip("To be activated manually for experiments.")

	if testing.Short() {
		t.Skip("Don't run full MCTS simulation in -short mode.")
	}
	thinkTime := time.Duration(1000) * time.Millisecond

	ge := hexz.NewGameEngineFlagz()

	mcts := hexz.NewMCTS()
	wroteBoard := false
	for !ge.IsDone() {
		m, stats := mcts.SuggestMove(ge, thinkTime, 0)
		if stats.MinQ() > 0.98 && mcts.LosingBoard != nil && mcts.WinningBoard != nil {
			// We are very sure we'll win. Let's see what the boards looks like.
			ExportSVG("losing_board.html",
				[]*hexz.Board{
					ge.Board(),
					mcts.WinningBoard,
					mcts.LosingBoard,
				},
				[]string{
					"Current board",
					"Winning board",
					"Losing board",
				})
			wroteBoard = true
			break
		}
		if !ge.MakeMove(m) {
			t.Fatal("Cannot make move")
		}
	}
	if !wroteBoard {
		t.Error("Did not write losing board")
	}
}
