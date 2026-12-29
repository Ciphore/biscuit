// Load generator for the isolated connector benchmark. Four persistent HTTP/2
// transports stand in for the tunnel's four connections to Cloudflare.
package main

import (
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type route struct {
	method, path string
	status       int
	slots        int
}

// slots is a request count per thousand. Keep GET and POST ring separate.
var routes = []route{
	{"POST", "/api/ping", 204, 650}, {"POST", "/api/visit", 200, 110},
	{"GET", "/api/pulse-public", 200, 170}, {"GET", "/api/stats", 200, 45},
	{"GET", "/api/ring", 200, 20}, {"POST", "/api/ring", 200, 5},
}

type job struct {
	seq       int
	scheduled time.Time
}
type result struct {
	index, code int
	elapsed     time.Duration
	err         error
}
type histogram struct {
	OK        int    `json:"ok"`
	Limited   int    `json:"limited"`
	Errors    int    `json:"errors"`
	P99       int    `json:"p99_ms"`
	LastError string `json:"last_error,omitempty"`
	bins      [5002]int
}

func (h *histogram) add(r result) {
	idx := min(int(r.elapsed.Milliseconds()), len(h.bins)-1)
	h.bins[idx]++
	switch {
	case r.err != nil:
		h.Errors++
		h.LastError = r.err.Error()
	case r.code == routes[r.index].status:
		h.OK++
	case r.code == 429 && routes[r.index].path == "/api/ring" && routes[r.index].method == "POST":
		h.Limited++
	default:
		h.Errors++
		h.LastError = fmt.Sprintf("HTTP %d", r.code)
	}
}
func (h *histogram) percentile99() int {
	target := ((h.OK+h.Limited+h.Errors)*99 + 99) / 100
	total := 0
	for i, n := range h.bins {
		total += n
		if total >= target {
			return i
		}
	}
	return 0
}
func pickRoute(seq int) int {
	slot := (seq * 643) % 1000
	for i, r := range routes {
		if slot < r.slots {
			return i
		}
		slot -= r.slots
	}
	panic("route weights must sum to 1000")
}
func send(c *http.Client, base string, j job, identity int) result {
	i := pickRoute(j.seq)
	spec := routes[i]
	var body io.Reader
	if spec.method == "POST" && spec.path == "/api/ring" {
		body = strings.NewReader(`{"color":"#ff0000","pattern":"solid"}`)
	}
	req, err := http.NewRequest(spec.method, base+spec.path, body)
	if err != nil {
		log.Fatal(err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept-Encoding", "gzip")
	req.Header.Set("User-Agent", fmt.Sprintf("Mozilla/5.0 Firefox/145.0 bench/%d", identity))
	req.Header.Set("CF-Connecting-IP", fmt.Sprintf("192.0.2.%d", identity%251+1))
	r := result{index: i}
	resp, err := c.Do(req)
	if err == nil {
		r.code = resp.StatusCode
		_, err = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if err == nil && resp.ProtoMajor != 2 {
			err = fmt.Errorf("expected HTTP/2, got %s", resp.Proto)
		}
	}
	r.err = err
	r.elapsed = time.Since(j.scheduled)
	return r
}
func main() {
	addr := flag.String("addr", "", "private bench host:port")
	tlsDir := flag.String("tls-dir", "", "bench CA and client certificate directory")
	duration := flag.Duration("duration", 30*time.Second, "run length")
	rate := flag.Int("rate", 0, "offered requests/s, 0 for closed loop")
	workers := flag.Int("workers", 96, "maximum client workers")
	flag.Parse()
	if *addr == "" || *tlsDir == "" || *duration <= 0 || *rate < 0 || *workers < 1 {
		flag.Usage()
		os.Exit(2)
	}
	ca, err := os.ReadFile(filepath.Join(*tlsDir, "ca.pem"))
	if err != nil {
		log.Fatal(err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(ca) {
		log.Fatal("invalid bench CA")
	}
	pair, err := tls.LoadX509KeyPair(filepath.Join(*tlsDir, "client.pem"), filepath.Join(*tlsDir, "client.key"))
	if err != nil {
		log.Fatal(err)
	}
	var clients [4]*http.Client
	for i := range clients {
		tr := &http.Transport{ForceAttemptHTTP2: true, DisableCompression: true, MaxConnsPerHost: 1, TLSClientConfig: &tls.Config{RootCAs: pool, ServerName: "biscuit-bench", Certificates: []tls.Certificate{pair}}}
		clients[i] = &http.Client{Transport: tr, Timeout: 5 * time.Second}
	}
	jobs := make(chan job, *workers)
	done := make(chan result, *workers)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(w + 1)))
			for j := range jobs {
				done <- send(clients[w%4], "https://"+*addr, j, rng.Intn(25000))
			}
		}(w)
	}
	start := time.Now()
	go func() {
		for seq := 0; time.Since(start) < *duration; seq++ {
			at := time.Now()
			if *rate > 0 {
				at = start.Add(time.Duration(float64(seq) / float64(*rate) * 1e9))
				time.Sleep(time.Until(at))
			}
			jobs <- job{seq, at}
		}
		close(jobs)
		wg.Wait()
		close(done)
	}()
	counts := make([]histogram, len(routes))
	for r := range done {
		counts[r.index].add(r)
	}
	byRoute := map[string]histogram{}
	errors := 0
	for i, r := range routes {
		counts[i].P99 = counts[i].percentile99()
		byRoute[r.method+" "+r.path] = counts[i]
		errors += counts[i].Errors
	}
	err = json.NewEncoder(os.Stdout).Encode(struct {
		Seconds float64              `json:"seconds"`
		Routes  map[string]histogram `json:"routes"`
	}{time.Since(start).Seconds(), byRoute})
	if err != nil {
		log.Fatal(err)
	}
	if errors > 0 {
		os.Exit(1)
	}
}
