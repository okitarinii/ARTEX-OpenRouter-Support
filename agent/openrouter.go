package agent

import "net/http"

// OpenRouter recommends two optional attribution headers so requests are credited to
// the calling app on openrouter.ai's public rankings. They do not affect whether a
// request succeeds. We send fixed ARTEX values, and only when the request does not
// already carry them (so an explicit per-request value would win).
//
//   - HTTP-Referer: the app's site URL, used for rankings on openrouter.ai.
//   - X-Title:      the app's display name. (OpenRouter also accepts X-OpenRouter-Title;
//     X-Title is the long-standing, widely supported spelling.)
const (
	openRouterReferer = "https://github.com/Autumn-27/artex"
	openRouterTitle   = "ARTEX"
)

// openRouterTransport injects OpenRouter's app-attribution headers, then delegates to
// base. It never changes the destination, method, or body.
type openRouterTransport struct{ base http.RoundTripper }

func (t *openRouterTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	q := req.Clone(req.Context())
	// Set with the exact header casing (bypassing net/http canonicalization, which
	// would turn "HTTP-Referer" into "Http-Referer") and only when absent.
	setHeaderIfAbsent(q.Header, "HTTP-Referer", openRouterReferer)
	setHeaderIfAbsent(q.Header, "X-Title", openRouterTitle)
	return t.base.RoundTrip(q)
}

// setHeaderIfAbsent sets key→value using the exact key casing, only when no value for
// that exact key is already present.
func setHeaderIfAbsent(h http.Header, key, value string) {
	if len(h[key]) == 0 {
		h[key] = []string{value}
	}
}
