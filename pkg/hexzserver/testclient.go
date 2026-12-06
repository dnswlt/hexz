package hexzserver

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/url"
	"strconv"
	"strings"

	"github.com/dnswlt/hexz/pkg/hexz"
)

type HexzTestClient struct {
	serverURL string
	client    *http.Client
}

func newHexzTestClient(serverURL string) (*HexzTestClient, error) {
	jar, err := cookiejar.New(nil)
	if err != nil {
		return nil, err
	}
	return &HexzTestClient{
		serverURL: serverURL,
		client: &http.Client{
			Jar: jar, // Set cookie jar for passing along playerId
		},
	}, nil
}

// Logs in the given user name. Subsequent requests will send along the
// cookie obtained during login.
func (c *HexzTestClient) login(name string) error {
	loginForm := url.Values{}
	loginForm.Add("name", name)
	loginResp, err := c.client.PostForm(c.serverURL+"/hexz/login", loginForm)
	if err != nil {
		return err
	}
	if loginResp.StatusCode != http.StatusOK {
		return fmt.Errorf("could not log in: %s", loginResp.Status)
	}
	return nil
}

// newFlagzGame (somewhat unsurprisingly) starts a new Flagz game.
func (c *HexzTestClient) newFlagzGame(singlePlayer bool) (gameID string, err error) {
	newGameForm := url.Values{}
	newGameForm.Add("type", string(hexz.GameTypeFlagz))
	newGameForm.Add("singlePlayer", strconv.FormatBool(singlePlayer))
	newGameResp, err := c.client.PostForm(c.serverURL+"/hexz/new", newGameForm)
	if err != nil {
		return "", fmt.Errorf("could not start new game: %s", err)
	}
	if newGameResp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("could not start new game: %s", newGameResp.Status)
	}
	p := newGameResp.Request.URL.Path
	i := strings.LastIndex(p, "/")
	if i == -1 {
		return "", fmt.Errorf("response URL path has no game ID: %s", p)
	}
	gameID = p[i+1:]
	if !isValidGameId(gameID) {
		return "", fmt.Errorf("invalid game ID: %q", gameID)
	}
	return
}

func (c *HexzTestClient) makeMove(gameId string, m *hexz.MoveRequest) error {
	data, err := json.Marshal(m)
	if err != nil {
		return fmt.Errorf("cannot marshal MoveRequest: %v", err)
	}
	resp, err := c.client.Post(c.serverURL+"/hexz/move/"+gameId, "application/json", bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("failed to make a move: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("failed to make a move: %s", resp.Status)
	}
	return nil
}

func (c *HexzTestClient) validMoves(gameId string) ([]*hexz.MoveRequest, error) {
	validMovesResp, err := c.client.Get(c.serverURL + "/hexz/moves/" + gameId)
	if err != nil {
		return nil, fmt.Errorf("cannot get valid moves: %v", err)
	}
	if validMovesResp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("cannot get valid moves: %s", validMovesResp.Status)
	}
	defer validMovesResp.Body.Close()
	dec := json.NewDecoder(validMovesResp.Body)
	var validMoves []*hexz.MoveRequest
	if err := dec.Decode(&validMoves); err != nil {
		return nil, fmt.Errorf("cannot unmarshal MoveRequest: %v", err)
	}
	return validMoves, nil
}

func (c *HexzTestClient) undoRedo(action string, gameId string, move int) error {
	data, err := json.Marshal(hexz.UndoRedoRequest{
		GameId:      gameId,
		Action:      action,
		CurrentMove: move,
	})
	if err != nil {
		return fmt.Errorf("cannot marshal UndoRedoRequest: %v", err)
	}
	resp, err := c.client.Post(c.serverURL+"/hexz/"+action+"/"+gameId, "application/json", bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("failed to %s: %v", action, err)
	}
	if resp.StatusCode != http.StatusOK {
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return fmt.Errorf("cannot read body of %s reponse: %v", action, err)
		}
		return fmt.Errorf("failed to %s a move: %s %q", action, resp.Status, string(body))
	}
	return nil
}

func (c *HexzTestClient) undo(gameId string, move int) error {
	return c.undoRedo("undo", gameId, move)
}

func (c *HexzTestClient) redo(gameId string, move int) error {
	return c.undoRedo("redo", gameId, move)
}

func (c *HexzTestClient) history(gameId string) (*hexz.GameHistoryResponse, error) {
	historyResp, err := c.client.Get(fmt.Sprintf("%s/hexz/history/%s", c.serverURL, gameId))
	if err != nil {
		return nil, fmt.Errorf("cannot get history: %s", err)
	}
	if historyResp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("cannot get history: %s", historyResp.Status)
	}
	defer historyResp.Body.Close()
	var hist *hexz.GameHistoryResponse
	if err := json.NewDecoder(historyResp.Body).Decode(&hist); err != nil {
		return nil, fmt.Errorf("cannot unmarshal %T: %s", hist, err)
	}
	return hist, nil
}

func (c *HexzTestClient) fetchGameInfos(urlSuffix string) ([]*hexz.GameInfo, error) {
	resp, err := c.client.Get(fmt.Sprintf("%s/hexz/%s", c.serverURL, urlSuffix))
	if err != nil {
		return nil, fmt.Errorf("cannot get %s: %v", urlSuffix, err)
	}
	defer resp.Body.Close()
	hist := []*hexz.GameInfo{}
	if err := json.NewDecoder(resp.Body).Decode(&hist); err != nil {
		return nil, fmt.Errorf("cannot unmarshal %T: %s", hist, err)
	}
	return hist, nil

}

func (c *HexzTestClient) activeGames() ([]*hexz.GameInfo, error) {
	return c.fetchGameInfos("activegames")
}

func (c *HexzTestClient) openGames() ([]*hexz.GameInfo, error) {
	return c.fetchGameInfos("opengames")

}

// Test client server event. Used to signal SSE errors back to clients.
type tcServerEvent struct {
	// Only one of the fields is populated
	s   *hexz.ServerEvent
	err error
}

// Establishes a SSE connection with the given URL and sends the "data:" part
// of each event through the returned channel.
// Clients should cancel the context to abort the SSE connection.
func (c *HexzTestClient) receiveEvents(ctx context.Context, url string) (<-chan tcServerEvent, error) {
	ch := make(chan tcServerEvent)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Add("Accept", "text/event-stream")
	req.Header.Add("Connection", "keep-alive")
	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("received status %s: %s", http.StatusText(resp.StatusCode), msg)
	}
	go func() {
		defer resp.Body.Close()
		defer close(ch)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Bytes()
			if len(line) == 0 || line[0] == ':' {
				// SSE separates messages by empty lines. Lines starting with a colon are ignored.
				continue
			}
			dataPrefix := []byte("data: ")
			if bytes.HasPrefix(line, dataPrefix) {
				var e tcServerEvent
				if err := json.Unmarshal(line[len(dataPrefix):], &e.s); err != nil {
					e.err = err
				}
				select {
				case ch <- e:
					break // sending the event was successful
				case <-ctx.Done():
					return
				}
			}
			// Ignore all other lines for now.
		}
	}()
	return ch, nil
}
