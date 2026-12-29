package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestSyntheticVisitorUA(t *testing.T) {
	for _, ua := range []string{
		"curl/8.7.1",
		"ApacheBench/2.3",
		"python-requests/2.32.0",
		"Mozilla/5.0 HeadlessChrome/120.0",
		"",
	} {
		if !syntheticVisitorUA(ua) {
			t.Fatalf("expected %q to be synthetic", ua)
		}
	}
	for _, ua := range []string{
		"Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 Chrome/150.0 Safari/537.36",
		"Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Version/18.0 Mobile/15E148 Safari/604.1",
		"Mozilla/5.0 Firefox/145.0",
	} {
		if syntheticVisitorUA(ua) {
			t.Fatalf("expected %q to be human", ua)
		}
	}
}

func TestRequestClientIPTrustsCloudflareOnlyFromLoopback(t *testing.T) {
	r := httptest.NewRequest("GET", "/", nil)
	r.RemoteAddr = "127.0.0.1:12345"
	r.Header.Set("CF-Connecting-IP", "203.0.113.9")
	if got := requestClientIP(r); got != "203.0.113.9" {
		t.Fatalf("loopback proxy CF IP = %q", got)
	}

	r = httptest.NewRequest("GET", "/", nil)
	r.RemoteAddr = "192.0.2.10:12345"
	r.Header.Set("CF-Connecting-IP", "203.0.113.9")
	if got := requestClientIP(r); got != "192.0.2.10" {
		t.Fatalf("direct client spoof was trusted: %q", got)
	}

	r = httptest.NewRequest("GET", "/", nil)
	r.RemoteAddr = ""
	r.Header.Set("CF-Connecting-IP", "203.0.113.9")
	if got := requestClientIP(r); got != "203.0.113.9" {
		t.Fatalf("unix-socket proxy CF IP = %q", got)
	}
}

func TestVisitorRecordingIgnoresLoadClients(t *testing.T) {
	s := &Server{visits: visitorFile{Unique: map[string]storedVisitor{}}, activeVisitors: map[string]time.Time{}}
	r := httptest.NewRequest("GET", "/", nil)
	r.RemoteAddr = "192.0.2.10:12345"
	r.Header.Set("User-Agent", "ApacheBench/2.3")
	s.recordVisit(r)
	if s.visits.TotalVisits != 0 || len(s.visits.Unique) != 0 {
		t.Fatalf("load-test client was counted: %+v", s.visits)
	}

	r.Header.Set("User-Agent", "Mozilla/5.0 Firefox/145.0")
	s.recordVisit(r)
	if s.visits.TotalVisits != 1 || len(s.visits.Unique) != 1 {
		t.Fatalf("browser was not counted: %+v", s.visits)
	}
	if got := s.activeVisitorCount(); got != 1 {
		t.Fatalf("active visitors = %d", got)
	}
	s.removePresence(r)
	if got := s.activeVisitorCount(); got != 0 {
		t.Fatalf("active visitors after leave = %d", got)
	}
}

func TestGzipBytesReusedCompressorRoundTrip(t *testing.T) {
	inputs := [][]byte{
		[]byte("first pulse payload"),
		bytes.Repeat([]byte("second, larger and different payload"), 20),
	}
	for i, input := range inputs {
		compressed := gzipBytes(input)
		if len(compressed) == 0 {
			t.Fatalf("compression %d returned empty output", i)
		}
		reader, err := gzip.NewReader(bytes.NewReader(compressed))
		if err != nil {
			t.Fatalf("compression %d did not produce gzip: %v", i, err)
		}
		plain, err := io.ReadAll(reader)
		if err != nil {
			t.Fatalf("compression %d did not decode: %v", i, err)
		}
		_ = reader.Close()
		if !bytes.Equal(plain, input) {
			t.Fatalf("compression %d round trip mismatch", i)
		}
	}
}

func TestPresenceExpiryAtCount(t *testing.T) {
	r := httptest.NewRequest("POST", "/api/ping", nil)
	r.Header.Set("User-Agent", "Mozilla/5.0 Firefox/145.0")
	s := &Server{activeVisitors: map[string]time.Time{"expired": time.Now().Add(-2 * presenceWindow)}}
	s.recordPresence(r)
	if len(s.activeVisitors) != 2 {
		t.Fatal("heartbeat unexpectedly swept the active map")
	}
	if got := s.activeVisitorCount(); got != 1 {
		t.Fatalf("active count = %d, want 1", got)
	}
	if _, ok := s.activeVisitors["expired"]; ok {
		t.Fatal("count retained an expired visitor")
	}
}

func TestFullSnapshotUsesPublishedCounterSample(t *testing.T) {
	sample := Stats{Timestamp: time.Now().UTC(), HTTP: HTTPLoad{RequestsTotal: 123, RequestsPerSecond: 45.6}, CPU: CPUInfo{PerCorePercent: []float64{12.345}, LoadAvg: []float64{0.456}}}
	_ = pulseFromStats(sample)
	s := &Server{sampledStats: sample}
	s.requestsTotal.Store(456)
	s.refreshFullSnapshot()
	var full Stats
	if err := json.Unmarshal(s.snapshot, &full); err != nil {
		t.Fatal(err)
	}
	if full.HTTP != sample.HTTP || !full.Timestamp.Equal(sample.Timestamp) || full.CPU.PerCorePercent[0] != 12.345 || full.CPU.LoadAvg[0] != 0.456 {
		t.Fatalf("full snapshot changed the counter sample or its precision: %+v", full)
	}
	if !s.lastReqTime.IsZero() {
		t.Fatal("deep collector advanced the HTTP sampler")
	}
}

func TestPulseIncludesThermalAndStorageSummaries(t *testing.T) {
	stats := Stats{
		Thermal: []ThermalZone{
			{Name: "thermal_zone0", Type: "cpu-thermal", Celsius: 48.14},
			{Name: "thermal_zone1", Type: "gpu-thermal", Celsius: 48.25},
			{Name: "thermal_zone2", Type: "soc-thermal", Celsius: 48.96},
		},
		Storage: []MountInfo{
			{Path: "/", UsePercent: 0},
			{Path: "/data", TotalBytes: 1024, UsePercent: 35.84},
		},
	}
	pulse := pulseFromStats(stats)
	if len(pulse.Thermal) != 3 {
		t.Fatalf("pulse thermal zones = %d", len(pulse.Thermal))
	}
	for _, zone := range pulse.Thermal {
		if zone.Name != "" {
			t.Fatalf("pulse thermal zone name was not stripped: %+v", zone)
		}
	}
	if len(pulse.Storage) != 1 || pulse.Storage[0].Path != "/data" || pulse.Storage[0].UsePercent < 35.79 || pulse.Storage[0].UsePercent > 35.81 {
		t.Fatalf("pulse storage = %+v", pulse.Storage)
	}
}

func TestRingEffectFrames(t *testing.T) {
	state := RingState{Color: "#8b5cf6"}
	for _, pattern := range ringPatternCycle {
		state.Pattern = pattern
		frame := ringEffectFrame(state, 3)
		if len(frame) != 72 {
			t.Fatalf("%s frame length = %d", pattern, len(frame))
		}
	}
	if _, ok := normalizeRingPattern("spin"); !ok {
		t.Fatal("spin should be valid")
	}
	if _, ok := normalizeRingPattern("strobe"); ok {
		t.Fatal("invalid pattern accepted")
	}
}

func TestRingColorAndPatternCycles(t *testing.T) {
	if got := nextRingValue("#00ff00", ringColorCycle); got != "#00e5ff" {
		t.Fatalf("next color = %s", got)
	}
	if got := nextRingValue("#ffffff", ringColorCycle); got != "#00ff00" {
		t.Fatalf("wrapped color = %s", got)
	}
	if got := nextRingValue("rainbow", ringPatternCycle); got != "solid" {
		t.Fatalf("wrapped pattern = %s", got)
	}
}

func TestFastUnixServerKeepAlivePostAndChunked(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "efu")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	path := filepath.Join(dir, "s.sock")
	listener, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = listener.Close() }()
	s := &Server{}
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/echo":
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/plain")
			w.Header().Set("Content-Length", strconv.Itoa(len(body)))
			_, _ = w.Write(body)
		case "/nocontent":
			w.WriteHeader(http.StatusNoContent)
		default:
			_, _ = w.Write([]byte("chunked"))
		}
	})
	go func() { _ = s.serveFastUnix(listener, handler) }()

	conn, err := net.Dial("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	reader := bufio.NewReader(conn)

	// Exercise keep-alive with a POST followed by a chunked response on one conn.
	_, _ = conn.Write([]byte("POST /echo HTTP/1.1\r\nHost: unix\r\nContent-Length: 5\r\n\r\nhello"))
	req, err := http.NewRequest(http.MethodPost, "http://unix/echo", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(reader, req)
	if err != nil {
		t.Fatal(err)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if string(body) != "hello" {
		t.Fatalf("echo body = %q", body)
	}

	_, _ = conn.Write([]byte("GET /chunked HTTP/1.1\r\nHost: unix\r\n\r\n"))
	req, err = http.NewRequest(http.MethodGet, "http://unix/chunked", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err = http.ReadResponse(reader, req)
	if err != nil {
		t.Fatal(err)
	}
	body, err = io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if string(body) != "chunked" {
		t.Fatalf("chunked body = %q", body)
	}
}

func TestSEOStaticAssetRoutes(t *testing.T) {
	etagOf := func(b []byte) string {
		sum := sha256.Sum256(b)
		return `"` + hex.EncodeToString(sum[:]) + `"`
	}
	robots := []byte("User-agent: *\nAllow: /\n")
	sitemap := []byte("<?xml version=\"1.0\"?><urlset/>")
	favicon := []byte("<svg xmlns=\"http://www.w3.org/2000/svg\"/>")
	ogPNG := []byte("\x89PNG\r\n\x1a\nfake")

	s := &Server{
		robots:      robots,
		robotsETag:  etagOf(robots),
		sitemap:     sitemap,
		sitemapETag: etagOf(sitemap),
		favicon:     favicon,
		faviconETag: etagOf(favicon),
		ogPNG:       ogPNG,
		ogPNGETag:   etagOf(ogPNG),
	}
	h := s.siteHandler()

	cases := []struct {
		path, ctype, cc string
		data            []byte
		etag            string
	}{
		{"/robots.txt", "text/plain; charset=utf-8", "public, max-age=3600", robots, s.robotsETag},
		{"/sitemap.xml", "application/xml; charset=utf-8", "public, max-age=3600", sitemap, s.sitemapETag},
		{"/favicon.svg", "image/svg+xml", "public, max-age=86400", favicon, s.faviconETag},
		{"/og.png", "image/png", "public, max-age=86400", ogPNG, s.ogPNGETag},
	}

	for _, tc := range cases {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, tc.path, nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d", tc.path, rec.Code)
		}
		if got := rec.Header().Get("Content-Type"); got != tc.ctype {
			t.Fatalf("GET %s Content-Type = %q, want %q", tc.path, got, tc.ctype)
		}
		if got := rec.Header().Get("Cache-Control"); got != tc.cc {
			t.Fatalf("GET %s Cache-Control = %q, want %q", tc.path, got, tc.cc)
		}
		if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
			t.Fatalf("GET %s nosniff = %q", tc.path, got)
		}
		if got := rec.Header().Get("ETag"); got != tc.etag {
			t.Fatalf("GET %s ETag = %q, want %q", tc.path, got, tc.etag)
		}
		if !bytes.Equal(rec.Body.Bytes(), tc.data) {
			t.Fatalf("GET %s body mismatch", tc.path)
		}

		recHead := httptest.NewRecorder()
		h.ServeHTTP(recHead, httptest.NewRequest(http.MethodHead, tc.path, nil))
		if recHead.Code != http.StatusOK || recHead.Body.Len() != 0 {
			t.Fatalf("HEAD %s status=%d len=%d", tc.path, recHead.Code, recHead.Body.Len())
		}

		req304 := httptest.NewRequest(http.MethodGet, tc.path, nil)
		req304.Header.Set("If-None-Match", tc.etag)
		rec304 := httptest.NewRecorder()
		h.ServeHTTP(rec304, req304)
		if rec304.Code != http.StatusNotModified {
			t.Fatalf("304 %s status = %d", tc.path, rec304.Code)
		}

		rec405 := httptest.NewRecorder()
		h.ServeHTTP(rec405, httptest.NewRequest(http.MethodPost, tc.path, nil))
		if rec405.Code != http.StatusMethodNotAllowed {
			t.Fatalf("POST %s status = %d", tc.path, rec405.Code)
		}
	}

	empty := (&Server{}).siteHandler()
	rec404 := httptest.NewRecorder()
	empty.ServeHTTP(rec404, httptest.NewRequest(http.MethodGet, "/robots.txt", nil))
	if rec404.Code != http.StatusNotFound {
		t.Fatalf("missing robots.txt status = %d", rec404.Code)
	}
}
