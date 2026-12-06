package hexzserver

import (
	"fmt"

	"github.com/dnswlt/hexz/internal/hlog"
	"github.com/dnswlt/hexz/pkg/hexz"
	pb "github.com/dnswlt/hexz/pkg/hexzpb"
)

var errUndoRedoEmpty = fmt.Errorf("undo/redo buffer is empty")

// GameRepr is the "handle" to a game that HTTP handlers should use.
// It contains a proto representation of the game, as well as a
// (lazily initialized) GameEngine representation.
type GameRepr struct {
	state  *pb.GameState
	engine hexz.GameEngine
}

func NewGameRepr(state *pb.GameState) *GameRepr {
	return &GameRepr{
		state: state,
	}
}

func (g *GameRepr) Engine() hexz.GameEngine {
	if g.engine == nil {
		var err error
		g.engine, err = hexz.DecodeGameEngine(g.state.EngineState)
		if err != nil {
			hlog.Fatalf("Cannot decode game engine: %v", err)
		}
	}
	return g.engine
}

func (g *GameRepr) State() *pb.GameState {
	return g.state
}

func (g *GameRepr) GameID() string {
	return g.State().GetGameInfo().Id
}

func (g *GameRepr) PubsubID() string {
	return g.State().GetGameInfo().PubsubChannelId
}

func (g *GameRepr) isCPUGame() bool {
	mode := g.State().GameInfo.CpuPlayerMode
	return mode == pb.CPUPlayerMode_EMBEDDED_CPU ||
		mode == pb.CPUPlayerMode_REMOTE_CPU
}

func (g *GameRepr) isCPUTurn() bool {
	if g.Engine().IsDone() {
		return false
	}
	turn := g.Engine().Board().Turn
	return turn == 2 && g.isCPUGame()
}

// Returns the most recent move made in the game, or nil if no move has been made yet.
func (g *GameRepr) LastMove() *pb.GameEngineMove {
	moves := g.State().GetUndoRedoState().GetMoves()
	if len(moves) == 0 {
		return nil
	}
	return moves[len(moves)-1]
}

func (g *GameRepr) PlayerNames() []string {
	names := make([]string, len(g.state.Players))
	for i, p := range g.state.Players {
		names[i] = p.Name
	}
	return names
}

func (g *GameRepr) PlayerNum(playerId string) int {
	for i, p := range g.state.Players {
		if p.Id == playerId {
			return i + 1
		}
	}
	return 0 // spectator
}

func (g *GameRepr) AddPlayer(p *pb.Player) {
	g.State().Players = append(g.State().Players, p)
	if g.AllPlayersJoined() {
		g.State().AllPlayersJoined = true
	}
}

func (g *GameRepr) AllPlayersJoined() bool {
	return len(g.State().Players) == g.Engine().NumPlayers()
}

func (g *GameRepr) Reset() {
	g.Engine().Reset()
	enc := g.Engine().Proto()
	g.state.EngineState = enc
	g.state.UndoRedoState.InitialState = enc
	// Remove undo/redo stack on reset.
	g.state.UndoRedoState.Moves = nil
	g.state.UndoRedoState.RedoMoves = nil
}

func (g *GameRepr) MakeMove(move hexz.GameEngineMove) error {
	if err := g.Engine().MakeMoveError(move); err != nil {
		return err
	}
	g.state.EngineState = g.Engine().Proto()
	g.state.UndoRedoState.Moves = append(g.state.UndoRedoState.Moves, move.Proto())
	return nil
}

// func (g *GameRepr) debugPrintUndoRedoStack(label string) {
// 	t := g.state.UndoRedoState.InitialState
// 	g.state.UndoRedoState.InitialState = nil
// 	fmt.Print(label, prototext.Format(g.state.UndoRedoState))
// 	g.state.UndoRedoState.InitialState = t
// }

func (g *GameRepr) Undo() error {
	s := g.State()
	if len(s.GetUndoRedoState().GetMoves()) == 0 {
		return errUndoRedoEmpty
	}
	ge, err := hexz.DecodeGameEngine(s.GetUndoRedoState().GetInitialState())
	if err != nil {
		return err
	}
	moves := s.UndoRedoState.Moves
	// Push last move onto the redo stack
	s.UndoRedoState.Moves = moves[:len(moves)-1]
	s.UndoRedoState.RedoMoves = append(s.UndoRedoState.RedoMoves, moves[len(moves)-1])
	// Make all moves from initial state to reach previous state.
	for i, move := range s.UndoRedoState.Moves {
		geMove := hexz.GameEngineMove{}
		geMove.FromProto(move)
		if err := ge.MakeMoveError(geMove); err != nil {
			return fmt.Errorf("undo: error making move #%d: %v: %v", i, move, err)
		}
	}
	g.engine = ge
	s.EngineState = ge.Proto()

	return nil
}

func (g *GameRepr) Redo() error {
	s := g.State()
	redoMoves := s.GetUndoRedoState().GetRedoMoves()
	if len(redoMoves) == 0 {
		return errUndoRedoEmpty
	}
	move := redoMoves[len(redoMoves)-1]

	// Remove move from redo stack. It will get pushed onto the undo stack in MakeMove.
	s.UndoRedoState.RedoMoves = redoMoves[:len(redoMoves)-1]
	geMove := hexz.GameEngineMove{}
	geMove.FromProto(move)
	if err := g.MakeMove(geMove); err != nil {
		return fmt.Errorf("redo: error making move: %v: %v", move, err)
	}

	return nil
}
