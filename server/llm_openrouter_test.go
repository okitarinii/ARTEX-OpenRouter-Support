package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/Autumn-27/artex/agent"
	"github.com/Autumn-27/artex/db"
)

// ConfigFrom("openrouter", ...) must normalize to the OpenRouter sentinel with our own
// default base URL, require an API key, and report the "openrouter" provider name.
func TestOpenRouterConfigFromDefaults(t *testing.T) {
	c := agent.ConfigFrom("openrouter", "", "", "", "")
	if c.Format != agent.FormatOpenRouter {
		t.Fatalf("format=%v, want FormatOpenRouter", c.Format)
	}
	if c.Provider() != "openrouter" {
		t.Fatalf("Provider()=%q", c.Provider())
	}
	if c.BaseURL != agent.DefaultOpenRouterBaseURL {
		t.Fatalf("BaseURL=%q, want default %q", c.BaseURL, agent.DefaultOpenRouterBaseURL)
	}
	if !c.NeedsAPIKey() {
		t.Fatal("openrouter must require an API key")
	}
}

// A keyed OpenRouter profile must be usable end to end: stored round-trips,
// loadProfileConfig accepts it, the task chain validates it, the failover pool
// includes it, and the connection test completes against a fake OpenAI endpoint.
func TestOpenRouterProfileLifecycle(t *testing.T) {
	skipWithoutDSN(t)
	m, err := NewManager(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	if m.pg == nil {
		db.SkipNoPG(t)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := New(ctx, m, t.TempDir(), t.TempDir(), t.TempDir())

	var gotReferer atomic.Value
	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotReferer.Store(r.Header.Get("HTTP-Referer"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","model":"openai/gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`))
	}))
	t.Cleanup(fake.Close)

	pid, err := m.pg.SaveProfile(&db.LLMProfile{
		Name: "openrouter-default", Format: "openrouter", Model: "openai/gpt-4o",
		BaseURL: fake.URL, APIKey: "sk-or-test", IsDefault: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _, _ = m.pg.Exec("DELETE FROM llm_profiles WHERE id=$1", pid) })

	if _, ok := s.loadProfileConfig(pid); !ok {
		t.Fatal("keyed openrouter profile must load")
	}
	if err := s.validateTaskProfileIDs([]int64{pid}); err != nil {
		t.Fatalf("task chain must accept openrouter: %v", err)
	}
	pool, err := m.pg.PoolProfiles()
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, p := range pool {
		if p.ID == pid {
			found = true
		}
	}
	if !found {
		t.Fatal("keyed openrouter profile must join the failover pool")
	}

	// Connection test: the stored key is used (api_key left empty in the form).
	body, _ := json.Marshal(map[string]any{
		"profile_id": pid, "provider": "openrouter", "model": "openai/gpt-4o",
		"base_url": fake.URL, "api_key": "", "streaming": false,
	})
	req := httptest.NewRequest(http.MethodPost, "/api/llm/test", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	s.testLLM(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("handler status %d", rec.Code)
	}
	var resp struct {
		OK    bool   `json:"ok"`
		Error string `json:"error"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &resp)
	if !resp.OK {
		t.Fatalf("connection test on openrouter failed: %s", resp.Error)
	}
	if v, _ := gotReferer.Load().(string); v != "https://github.com/Autumn-27/artex" {
		t.Fatalf("attribution header not sent on wire: HTTP-Referer=%q", v)
	}
}

// Model listing for OpenRouter hits the OpenAI-compatible {base}/models endpoint with
// a Bearer key and returns the catalog.
func TestOpenRouterListModels(t *testing.T) {
	skipWithoutDSN(t)
	var gotPath, gotAuth atomic.Value
	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath.Store(r.URL.Path)
		gotAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"openai/gpt-4o"},{"id":"anthropic/claude-sonnet-4"}]}`))
	}))
	t.Cleanup(fake.Close)

	m, err := NewManager(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	if m.pg == nil {
		db.SkipNoPG(t)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := New(ctx, m, t.TempDir(), t.TempDir(), t.TempDir())
	s.allowLoopbackModels = true

	body, _ := json.Marshal(map[string]any{"provider": "openrouter", "base_url": fake.URL, "api_key": "sk-or-test"})
	req := httptest.NewRequest(http.MethodPost, "/api/llm/models", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	s.pgListModels(rec, req)
	var resp struct {
		OK     bool     `json:"ok"`
		Models []string `json:"models"`
		Error  string   `json:"error"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &resp)
	if !resp.OK || len(resp.Models) != 2 {
		t.Fatalf("openrouter model list failed: ok=%v models=%v err=%s", resp.OK, resp.Models, resp.Error)
	}
	if p, _ := gotPath.Load().(string); p != "/models" {
		t.Fatalf("models path=%q, want /models", p)
	}
	if a, _ := gotAuth.Load().(string); a != "Bearer sk-or-test" {
		t.Fatalf("Authorization=%q, want Bearer sk-or-test", a)
	}
}
