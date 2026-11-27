package agent

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/norma/llm"
)

// ConfigFrom("openrouter", ...) must resolve to the OpenRouter sentinel with our own
// default base URL and a vendor/model default, and must require an API key.
func TestOpenRouterConfigFromDefaults(t *testing.T) {
	c := ConfigFrom("openrouter", "", "", "", "")
	if c.Format != FormatOpenRouter {
		t.Fatalf("format=%v, want FormatOpenRouter", c.Format)
	}
	if c.Provider() != "openrouter" {
		t.Fatalf("Provider()=%q", c.Provider())
	}
	if c.BaseURL != DefaultOpenRouterBaseURL {
		t.Fatalf("BaseURL=%q, want default %q", c.BaseURL, DefaultOpenRouterBaseURL)
	}
	if c.Model == "" {
		t.Fatal("model must default to a non-empty vendor/model slug")
	}
	if !c.NeedsAPIKey() {
		t.Fatal("openrouter must require an API key")
	}
	// A pasted full endpoint URL is tolerated (the provider appends /chat/completions).
	e := ConfigFrom("openrouter", "openai/gpt-4o", "https://openrouter.ai/api/v1/chat/completions", "k", "")
	if e.BaseURL != "https://openrouter.ai/api/v1" {
		t.Fatalf("full endpoint URL not normalized: %q", e.BaseURL)
	}
	// A custom base URL (self-hosted relay) is preserved as typed.
	k := ConfigFrom("openrouter", "m", "https://relay.example/api/v1", "k", "")
	if k.BaseURL != "https://relay.example/api/v1" {
		t.Fatalf("custom base URL changed: %q", k.BaseURL)
	}
}

// FromEnv resolves openrouter via an explicit provider and via inference from the key,
// defaults the base URL, and stays unusable without a key.
func TestOpenRouterFromEnv(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("ARTEX_LLM_BASE_URL", "")
	t.Setenv("ARTEX_LLM_MODEL", "")

	t.Setenv("ARTEX_LLM_PROVIDER", "openrouter")
	t.Setenv("OPENROUTER_API_KEY", "sk-or-test")
	c, ok := FromEnv()
	if !ok || c.Format != FormatOpenRouter || c.APIKey != "sk-or-test" {
		t.Fatalf("explicit provider: ok=%v format=%v key=%q", ok, c.Format, c.APIKey)
	}
	if c.BaseURL != DefaultOpenRouterBaseURL {
		t.Fatalf("env base URL not defaulted: %q", c.BaseURL)
	}
	// Without a key, the config is not usable.
	t.Setenv("OPENROUTER_API_KEY", "")
	if _, ok := FromEnv(); ok {
		t.Fatal("openrouter without a key must be unusable")
	}
	// Inference: only OPENROUTER_API_KEY set, no explicit provider.
	t.Setenv("ARTEX_LLM_PROVIDER", "")
	t.Setenv("OPENROUTER_API_KEY", "sk-or-test")
	c, ok = FromEnv()
	if !ok || c.Provider() != "openrouter" {
		t.Fatalf("inference: ok=%v provider=%q", ok, c.Provider())
	}
}

// The provider built from an OpenRouter config speaks OpenAI Chat Completions on the
// wire, passes the real key as a Bearer token, and injects OpenRouter's attribution
// headers (HTTP-Referer / X-Title) on every request.
func TestOpenRouterInjectsAttributionHeaders(t *testing.T) {
	var gotReferer, gotTitle, gotAuth atomic.Value
	fake := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotReferer.Store(r.Header.Get("HTTP-Referer"))
		gotTitle.Store(r.Header.Get("X-Title"))
		gotAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","model":"openai/gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`))
	}))
	t.Cleanup(fake.Close)

	cfg := ConfigFrom("openrouter", "openai/gpt-4o", fake.URL, "sk-or-test", "")
	cfg.Stream = false // non-streaming: the fake answers one plain JSON body
	prov, err := cfg.NewProvider()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req := llm.CompletionRequest{Messages: []llm.Message{llm.UserText("ping")}}
	if _, _, _, err := prov.Complete(ctx, req); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if v, _ := gotReferer.Load().(string); v != openRouterReferer {
		t.Fatalf("HTTP-Referer=%q, want %q", v, openRouterReferer)
	}
	if v, _ := gotTitle.Load().(string); v != openRouterTitle {
		t.Fatalf("X-Title=%q, want %q", v, openRouterTitle)
	}
	if v, _ := gotAuth.Load().(string); v != "Bearer sk-or-test" {
		t.Fatalf("Authorization=%q, want Bearer sk-or-test", v)
	}
}
