package download

import (
	"errors"
	"net/url"
)

// RedactURL strips the query string, fragment and userinfo from rawURL so
// signed CDN URLs (e.g. "https://cdn.example/obj?X-Amz-Signature=SECRET")
// can never leak into errors, progress events or logs. It returns
// "<unparseable URL>" when rawURL cannot be parsed — the raw input is never
// echoed back, because an unparseable URL may still carry credentials.
func RedactURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "<unparseable URL>"
	}
	u.User = nil
	u.RawQuery = ""
	u.Fragment = ""
	u.RawFragment = ""
	return u.String()
}

// redactURLError rebuilds a *url.Error (whose message embeds the raw,
// potentially signed URL) with a redacted URL. Any other error is returned
// unchanged.
func redactURLError(err error) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return &url.Error{Op: ue.Op, URL: RedactURL(ue.URL), Err: ue.Err}
	}
	return err
}
