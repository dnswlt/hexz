package hexzserver

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/dnswlt/hexz/internal/hexzmem"
	"github.com/dnswlt/hexz/internal/hexzsql"
	"github.com/dnswlt/hexz/pkg/hexz"
	"github.com/dnswlt/hexz/pkg/hexzpb"
)

var (
	// This is typically going to be postgres://hexz_test:hexz_test@localhost:5432/hexz_test
	testPostgresURL = flag.String("test-postgres-url", "", "URL to PostgreSQL DB for integration tests")
	testRedisAddr   = flag.String("test-redis-addr", "", "Address of the (e.g. \"localhost:6379\") for integration tests")
)

func testServerConfig(t *testing.T) *ServerConfig {
	historyRoot := t.TempDir()
	return &ServerConfig{
		ServerHost:        "localhost",
		ServerPort:        8999,
		URLPathPrefix:     "/hexz",
		DocumentRoot:      "./resources",
		GameHistoryRoot:   historyRoot,
		DebugMode:         true,
		LoginTTL:          24 * time.Hour, // By default, don't auto-log out players in tests.
		InactivityTimeout: 1 * time.Hour,
		CPUPlayerMode:     hexzpb.CPUPlayerMode_EMBEDDED_CPU,
		RedisAddr:         *testRedisAddr,
		PostgresURL:       *testPostgresURL,
	}
}

func newTestStatelessServer(t testing.TB, config *ServerConfig) (*StatelessServer, error) {
	t.Helper()
	templateDir := "../../resources/templates"
	renderer, err := NewRenderer(templateDir)
	if err != nil {
		absPath, _ := filepath.Abs(templateDir)
		return nil, fmt.Errorf("failed to created renderer in directory %s: %v", absPath, err)
	}
	var playerStore hexzmem.PlayerStore
	var gameStore hexzmem.GameStore
	if config.RedisAddr != "" {
		rc, err := hexzmem.NewRedisClient(&hexzmem.RedisClientConfig{
			Addr:     config.RedisAddr,
			LoginTTL: config.LoginTTL,
			GameTTL:  config.InactivityTimeout,
			DB:       1, // Use testing DB
		})
		if err != nil {
			return nil, fmt.Errorf("failed to create Redis client: %v", err)
		}
		playerStore = &hexzmem.RemotePlayerStore{RedisClient: rc}
		gameStore = rc
	} else {
		playerStore, err = hexzmem.NewInMemoryPlayerStore(config.LoginTTL)
		if err != nil {
			return nil, err
		}
		gameStore = hexzmem.NewInMemoryGameStore(config.InactivityTimeout)
	}
	b := NewStatelessServerBuilder(config, playerStore, gameStore, renderer)
	if config.PostgresURL != "" {
		var dbStore hexzsql.DatabaseStore
		dbStore, err := hexzsql.NewPostgresStore(context.Background(), config.PostgresURL)
		if err != nil {
			t.Fatalf("error connecting to postgres: %s", err)
		}
		b = b.WithDatabaseStore(dbStore)
	}
	return b.Build(), nil
}

func TestGetRemoteIP(t *testing.T) {
	tests := []struct {
		name       string
		remoteAddr string
		header     map[string]string
		want       string
	}{
		{
			name:       "x_real_ip",
			remoteAddr: "1.2.3.4",
			header: map[string]string{
				"X-Real-IP":       "8.8.8.8",
				"X-Forwarded-For": "8.8.8.128, 9.9.9.9",
			},
			want: "8.8.8.8",
		},
		{
			name:       "x_forwarded_for_1",
			remoteAddr: "1.2.3.4",
			header: map[string]string{
				"X-Forwarded-For": "8.8.8.8",
			},
			want: "8.8.8.8",
		},
		{
			name:       "x_forwarded_for_2",
			remoteAddr: "1.2.3.4",
			header: map[string]string{
				"X-Forwarded-For": "8.8.8.8, 9.9.9.9",
			},
			want: "8.8.8.8",
		},
		{
			name:       "remote_addr_v4",
			remoteAddr: "1.2.3.4:8080",
			want:       "1.2.3.4",
		},
		{
			name:       "remote_addr_v4_no_port",
			remoteAddr: "1.2.3.4",
			want:       "",
		},
		{
			name:       "remote_addr_v6",
			remoteAddr: "[1fff:0:a88:85a3::ac1f]:8001",
			want:       "1fff:0:a88:85a3::ac1f",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			header := make(http.Header)
			// Add headers explicitly. This ensures their names will be canonicalized.
			// (e.g., X-Real-IP becomes X-Real-Ip).
			for h, v := range tc.header {
				header.Add(h, v)
			}
			r := &http.Request{
				RemoteAddr: tc.remoteAddr,
				Header:     header,
			}
			if addr := getRemoteIP(r); addr != tc.want {
				t.Errorf("getRemoteIP: want %q, got %q", tc.want, addr)
			}
		})
	}
}

func TestValidPlayerName(t *testing.T) {
	tests := []struct {
		name   string
		accept bool
	}{
		{"abc", true},
		{"abc.def", true},
		{"abc_def-123", true},
		{"1digit", true},
		{"HANS", true},
		{"Mørän", true},
		{"Jérôme", true},
		{"Strüßenbähn", true},
		{"My Best", true},
		{"My  Best", false}, // No consecutive spaces in the middle
		{"123", false},      // Need at least one latin character
		{"_letter-or.digit", true},
		{"ab", false},        // Too short
		{"jens$", false},     // Invalid character
		{"user@host", false}, // Invalid character
		{" voodoo ", false},  // Spaces at the ends
		{"", false},
		{"verylongusernamesarenotallowedalright", false},
	}
	for i, test := range tests {
		t.Run(fmt.Sprintf("#%d", i), func(t *testing.T) {
			if err := validatePlayerName(test.name); (err == nil) != test.accept {
				t.Errorf("unexpected error result for name %s: %v", test.name, err)
			}
		})
	}
}

func TestValidateEmailAddress(t *testing.T) {
	tests := []struct {
		name    string
		address string
		accept  bool
	}{
		// Should be rejected:
		{"empty", "", false},
		{"no @", "abc", false},
		{"no .tld", "abc@bar", false},
		{"umlauts", "juerg@käse.ch", false}, // IDNA not supported yet.
		{"double dot", "abc@bar..foo", false},
		{"with_name", "Hans Meier <hm@example.com>", false},
		// Should be accepted:
		{"simpleOK", "abc@foo.bar", true},
		{"dot_plus", "johnnie.walker+notify@example.com", true},
		{"underscore_UPPER", "johnnie_walker@TRI.example.com", true},
		{"dash", "hooli--twice@games.com", true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := ValidateEmailAddress(tc.address); (err == nil) != tc.accept {
				t.Errorf("unexpected error result for address %s: %v", tc.address, err)
			}
		})
	}
}

func TestValidatePassword(t *testing.T) {
	tests := []struct {
		name     string
		password string
		accept   bool
	}{
		// Should be rejected:
		{"empty", "", false},
		{"short", "12aB$", false},
		{"space", "aB3$ xxx", false},
		{"too_long", "51826d61a7d18c3c0e1e500464faf3dc8688ce7c1e181194bd1f77a770f3ac5f3f4155fdX", false},
		// Should be accepted:
		{"long_ok", "51826d61a7d18c3c0e1e500464faf3dc8688ce7c1e181194bd1f77a770f3ac5f3f4155fd", true},
		{"two_classes", "simpleOK", true},
		{"umlauts", "käse-straße.123", true},
		{"specials", "<a1!@#$%^&*()_+=-,./<>?|\\", true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := validatePassword(tc.password); (err == nil) != tc.accept {
				t.Errorf("unexpected error result for password %s: %v", tc.password, err)
			}
		})
	}
}

func TestHandleNewGame(t *testing.T) {
	cfg := testServerConfig(t)
	s, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal("Could not create server:", err)
	}
	testServer := httptest.NewServer(s.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new single player game.
	if _, err := c.newFlagzGame(true); err != nil {
		t.Fatal(err)
	}
}

func containsGameID(infos []*hexz.GameInfo, gameID string) bool {
	return slices.ContainsFunc(infos, func(info *hexz.GameInfo) bool {
		return info.Id == gameID
	})
}

func TestListActiveGames1P(t *testing.T) {
	// Starts a single player game. Expects the game to appear as an active game.
	if testing.Short() {
		t.Skip("Don't run http tests in -short mode.")
	}
	cfg := testServerConfig(t)
	s, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal("Could not create server:", err)
	}
	testServer := httptest.NewServer(s.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new single player game.
	gameID, err := c.newFlagzGame(true)
	if err != nil {
		t.Fatal(err)
	}
	// Should not be listed under open games: it's 1P.
	openGames, err := c.openGames()
	if err != nil {
		t.Fatal("Could not get active games:", err)
	}
	if containsGameID(openGames, gameID) {
		t.Errorf("Game %s should not be part of open games", gameID)
	}
	// Should be listed under active games immediately.
	activeGames, err := c.activeGames()
	if err != nil {
		t.Fatal("Could not get active games:", err)
	}
	if !containsGameID(activeGames, gameID) {
		t.Errorf("Active games does not contain game %s", gameID)
	}
}

func TestListActiveGames2P(t *testing.T) {
	// Starts a 2 player game. Expects the game to appear as an open game after creation,
	// and as an active game after the second player joined.
	if testing.Short() {
		t.Skip("Don't run http tests in -short mode.")
	}
	cfg := testServerConfig(t)
	s, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal("Could not create server:", err)
	}
	testServer := httptest.NewServer(s.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new single player game.
	gameID, err := c.newFlagzGame(false)
	if err != nil {
		t.Fatal(err)
	}
	// Should be listed under open games: it's 1P.
	openGames, err := c.openGames()
	if err != nil {
		t.Fatal("Could not get open games:", err)
	}
	if !containsGameID(openGames, gameID) {
		t.Fatalf("Open games does not contain %s", gameID)
	}
	// Should not be listed under active games immediately.
	activeGames, err := c.activeGames()
	if err != nil {
		t.Fatal("Could not get active games:", err)
	}
	if containsGameID(activeGames, gameID) {
		t.Errorf("Active games contains %s", gameID)
	}
	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	_, err = c.receiveEvents(ctx1, testServer.URL+"/hexz/sse/"+openGames[0].Id)
	if err != nil {
		t.Fatalf("Could not receive events for P1: %v", err)
	}
	// Second player joins.
	c2, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create 2nd client: %s", err)
	}
	if err := c2.login("testuser_2"); err != nil {
		t.Fatal(err)
	}
	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	_, err = c2.receiveEvents(ctx2, testServer.URL+"/hexz/sse/"+openGames[0].Id)
	if err != nil {
		t.Fatalf("Could not receive events for P2: %v", err)
	}

	// Now the game should no longer be open.
	openGames, err = c.openGames()
	if err != nil {
		t.Fatal("Could not get open games:", err)
	}
	if containsGameID(openGames, gameID) {
		t.Fatalf("Open games contains %s", gameID)
	}
	// Should now be listed under active games.
	activeGames, err = c.activeGames()
	if err != nil {
		t.Fatal("Could not get active games:", err)
	}
	if !containsGameID(activeGames, gameID) {
		t.Errorf("Active games does not contain %s", gameID)
	}
}

func TestURLJoinPath(t *testing.T) {
	tests := []struct {
		prefix string
		suffix string
		want   string
	}{
		{"", "", ""},
		{"", "/foo", "/foo"},
		{"", "foo", "foo"},
		{"/foo", "", "/foo"},
		{"foo", "", "foo"},
		{"/foo/", "/bar", "/foo/bar"},
		{"/foo/", "/bar/", "/foo/bar/"},
		{"/foo", "", "/foo"},
		{"/foo", "/", "/foo/"},
		{"", "/bar", "/bar"},
	}
	for _, tc := range tests {
		if got := urlJoinPath(tc.prefix, tc.suffix); got != tc.want {
			t.Errorf("Invalid prefix: got %q, want %q", got, tc.want)
		}
	}
}

// Process SSE ServerEvents and return boards with strictly monotonically increasing move numbers.
func receiveBoards(ctx context.Context, eventCh <-chan tcServerEvent) <-chan *hexz.BoardView {
	boardCh := make(chan *hexz.BoardView)
	go func() {
		defer close(boardCh)
		moveNum := -1
		for {
			select {
			case e := <-eventCh:
				if e.s.Board != nil {
					if e.s.Board.Move > moveNum {
						moveNum = e.s.Board.Move
						boardCh <- e.s.Board
					}
				}
				// Ignore errors and events without a new board.
			case <-ctx.Done():
				return
			}
		}
	}()
	return boardCh
}

func TestHistoryDatabase(t *testing.T) {
	if *testPostgresURL == "" {
		t.Skip("--test-postgres-url is not set, skipping database integration test")
	}
	cfg := testServerConfig(t)
	cfg.CpuThinkTime = 1 * time.Millisecond // We want a fast test, not smart moves.
	srv, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal(err)
	}

	testServer := httptest.NewServer(srv.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new single player game.
	gameId, err := c.newFlagzGame(true)
	if err != nil {
		t.Fatal(err)
	}
	// Receive SSE events.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	eventCh, err := c.receiveEvents(ctx, testServer.URL+"/hexz/sse/"+gameId)
	if err != nil {
		t.Fatalf("cannot receive events for game %s: %s", gameId, err)
	}
	boardCh := receiveBoards(ctx, eventCh)
	finished := false
	maxMoves := 11 * 10 // board rows * cells per row: upper bound for possible moves
	moves := 0
GameLoop:
	for ; !finished && moves < maxMoves; moves++ {
		// Receive boards until the game is finished or it's our turn again.
		for {
			board := <-boardCh
			if board.State == hexz.Finished {
				finished = true
				break GameLoop
			}
			if board.Turn == 1 {
				break
			}
			moves++ // Count move of P2
		}
		// Get valid moves.
		validMoves, err := c.validMoves(gameId)
		if err != nil {
			t.Errorf("could not get valid moves: %v", err)
			break
		}
		if len(validMoves) == 0 {
			t.Errorf("No valid move despite game not having finished")
			break
		}
		// Make move.
		if err := c.makeMove(gameId, validMoves[0]); err != nil {
			t.Errorf("could not make move: %v", err)
			break
		}
	}
	hist, err := c.history(gameId)
	if err != nil {
		t.Fatalf("could not get history: %v", err)
	}
	if hist.GameId != gameId {
		t.Errorf("wrong game ID in history: want %s, got %s", gameId, hist.GameId)
	}
	if len(hist.Entries) != moves+1 {
		// History entries should be the initial board and one per move.
		t.Errorf("Want %d history entries, got %d", moves, len(hist.Entries))
	}
}

func TestFlagzUndo(t *testing.T) {
	if testing.Short() {
		t.Skip("Don't run http tests in -short mode.")
	}
	cfg := testServerConfig(t)
	cfg.CpuThinkTime = 1 * time.Millisecond // We want a fast test, not smart moves.
	srv, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal(err)
	}
	testServer := httptest.NewServer(srv.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new two player game (so the CPU doesn't interfere).
	gameId, err := c.newFlagzGame(false)
	if err != nil {
		t.Fatal(err)
	}
	// Receive SSE events.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	eventCh, err := c.receiveEvents(ctx, testServer.URL+"/hexz/sse/"+gameId)
	if err != nil {
		t.Fatalf("cannot receive events for game %s: %s", gameId, err)
	}
	go func() {
		for range eventCh {
			// Consume and ignore all events
		}
	}()
	// Make one random move:
	validMoves, err := c.validMoves(gameId)
	if err != nil {
		t.Fatalf("could not get valid moves: %v", err)
	}
	if len(validMoves) < 2 {
		t.Fatalf("No valid moves despite game not having finished")
	}
	if err := c.makeMove(gameId, validMoves[0]); err != nil {
		t.Fatalf("could not make move: %v", err)
	}
	// Undo the move:
	if err := c.undo(gameId, 1); err != nil {
		t.Fatalf("undo failed: %v", err)
	}
	// Redo the move:
	if err := c.redo(gameId, 0); err != nil {
		t.Fatalf("undo failed: %v", err)
	}
	// Undo the move (again):
	if err := c.undo(gameId, 1); err != nil {
		t.Fatalf("undo failed: %v", err)
	}
	// Now make a different first move:
	if err := c.makeMove(gameId, validMoves[1]); err != nil {
		t.Fatalf("could not make move: %v", err)
	}
}

// Longish test that starts a server, logs in a new player, starts a new
// single-player flagz game and plays it till the end using random moves.
func TestFlagzSinglePlayer(t *testing.T) {
	if testing.Short() {
		t.Skip("Don't run http tests in -short mode.")
	}
	cfg := testServerConfig(t)
	cfg.CpuThinkTime = 1 * time.Millisecond // We want a fast test, not smart moves.
	srv, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal(err)
	}

	testServer := httptest.NewServer(srv.createMux())
	defer testServer.Close()

	c, err := newHexzTestClient(testServer.URL)
	if err != nil {
		t.Fatalf("could not create client: %s", err)
	}
	// Log in.
	if err := c.login("testuser"); err != nil {
		t.Fatal(err)
	}
	// Start a new single player game.
	gameId, err := c.newFlagzGame(true)
	if err != nil {
		t.Fatal(err)
	}
	// Receive SSE events.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	eventCh, err := c.receiveEvents(ctx, testServer.URL+"/hexz/sse/"+gameId)
	if err != nil {
		t.Fatalf("cannot receive events for game %s: %s", gameId, err)
	}
	boardCh := receiveBoards(ctx, eventCh)
	<-boardCh // Ignore first broadcast of the initial board.
	finished := false
	maxMoves := 11 * 10 // board rows * cells per row: upper bound for possible moves
	moves := 0
	for ; !finished && moves < maxMoves; moves++ {
		// Get valid moves.
		validMoves, err := c.validMoves(gameId)
		if err != nil {
			t.Errorf("could not get valid moves: %v", err)
			break
		}
		if len(validMoves) == 0 {
			t.Errorf("No valid move despite game not having finished")
			break
		}
		// Make move.
		if err := c.makeMove(gameId, validMoves[0]); err != nil {
			t.Errorf("could not make move: %v", err)
			break
		}
		// Receive boards until the game is finished or it's our turn again.
		for {
			board := <-boardCh
			if board.State == hexz.Finished {
				finished = true
				break
			}
			if board.Turn == 1 {
				break
			}
		}
	}
	if !finished {
		t.Errorf("did not finish the game after %d moves", moves)
	}
}

func TestStaticCacheControl(t *testing.T) {
	cfg := testServerConfig(t)
	cfg.DocumentRoot = "../../resources"
	cfg.VCSRevision = "0123456789abcdef" // Truncated to 12 characters in URLs.
	s, err := newTestStatelessServer(t, cfg)
	if err != nil {
		t.Fatal("Could not create server:", err)
	}
	testServer := httptest.NewServer(s.createMux())
	defer testServer.Close()

	get := func(t *testing.T, url string, header http.Header) *http.Response {
		t.Helper()
		req, err := http.NewRequest(http.MethodGet, url, nil)
		if err != nil {
			t.Fatal(err)
		}
		for k, vs := range header {
			req.Header[k] = vs
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp
	}
	base := testServer.URL + "/hexz/static/js/game.js"
	tests := []struct {
		name string
		url  string
		want string
	}{
		{"current revision", base + "?v=0123456789ab", "public, max-age=31536000, immutable"},
		{"stale revision", base + "?v=0000000000ab", "no-cache"},
		{"unversioned", base, "no-cache"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp := get(t, tc.url, nil)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("GET %s: status %d", tc.url, resp.StatusCode)
			}
			if got := resp.Header.Get("Cache-Control"); got != tc.want {
				t.Errorf("Cache-Control: got %q, want %q", got, tc.want)
			}
		})
	}
	// Revalidating an unchanged unversioned resource is cheap: 304 Not Modified.
	resp := get(t, base, nil)
	lastModified := resp.Header.Get("Last-Modified")
	if lastModified == "" {
		t.Fatal("no Last-Modified header")
	}
	resp = get(t, base, http.Header{"If-Modified-Since": {lastModified}})
	if resp.StatusCode != http.StatusNotModified {
		t.Errorf("revalidation: got status %d, want %d", resp.StatusCode, http.StatusNotModified)
	}
}
