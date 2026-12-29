// This bench replaces the remote edge with a nearby authenticated HTTP/2 client.
// Build alongside a private copy of the site's main.go using build.sh.
package main

import (
	"crypto/tls"
	"crypto/x509"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/pprof"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/cloudflare/cloudflared/config"
	"github.com/cloudflare/cloudflared/connection"
	"github.com/cloudflare/cloudflared/flow"
	"github.com/cloudflare/cloudflared/ingress"
	"github.com/cloudflare/cloudflared/proxy"
	"github.com/rs/zerolog"
)

type labOrchestrator struct {
	connection.Orchestrator
	origin connection.OriginProxy
}

func (o labOrchestrator) GetOriginProxy() (connection.OriginProxy, error) { return o.origin, nil }

type localSite struct {
	ingress.OriginService
	handler http.Handler
}

// cloudflared requires response metadata before the first data frame. Some site
// handlers rely on Go's implicit 200, and explicitly write bodies for HEAD.
type siteWriter struct {
	http.ResponseWriter
	committed bool
	head      bool
}

func (w *siteWriter) WriteHeader(code int) {
	if !w.committed {
		w.committed = true
		w.ResponseWriter.WriteHeader(code)
		proxy.CountBenchResponse(code)
	}
}
func (w *siteWriter) Write(b []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	if w.head {
		return len(b), nil
	}
	return w.ResponseWriter.Write(b)
}
func (s localSite) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// Only the authenticated bench edge enters this handler. Keep the TCP site
	// listener separate so it continues to derive identity from its own peer.
	r.RemoteAddr = "@"
	dst := &siteWriter{ResponseWriter: w, head: r.Method == http.MethodHead}
	s.handler.ServeHTTP(dst, r)
	dst.WriteHeader(http.StatusOK)
}

func privateSite(dir string) *Server {
	frame := filepath.Join(dir, "frame")
	if err := os.WriteFile(frame, nil, 0600); err != nil {
		log.Fatal(err)
	}
	os.Setenv("ECHO_SITE_RING_DEVICE", frame)
	os.Setenv("ECHO_SITE_RING_EXCLUSIVE", "0")
	return newServer(filepath.Join(dir, "visits"), filepath.Join(dir, "ring"), filepath.Join(dir, "operator"), filepath.Join(dir, "runtime"), filepath.Join(dir, "crash"))
}

func main() {
	mode := flag.String("mode", "", "origin, split or fused")
	state := flag.String("state", "", "private state directory")
	socket := flag.String("socket", "", "private Unix socket")
	addr := flag.String("addr", "", "bench TLS listen address")
	certdir := flag.String("tls-dir", "", "directory containing ephemeral bench keys")
	directAddr := flag.String("direct-addr", "", "optional direct TLS listener for the same fused site")
	profilePort := flag.Uint("profile-port", 0, "optional loopback CPU profiler port")
	flag.Parse()
	if *mode != "origin" && *mode != "split" && *mode != "fused" {
		log.Fatal("unknown mode")
	}
	if !filepath.IsAbs(*socket) || !filepath.IsAbs(*state) {
		log.Fatal("absolute state and socket paths required")
	}
	if err := os.MkdirAll(*state, 0700); err != nil {
		log.Fatal(err)
	}
	if *profilePort != 0 {
		mux := http.NewServeMux()
		mux.HandleFunc("GET /debug/pprof/profile", pprof.Profile)
		ln, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", *profilePort))
		if err != nil {
			log.Fatal(err)
		}
		go func() { log.Fatal(http.Serve(ln, mux)) }()
	}
	if *mode == "origin" {
		s := privateSite(*state)
		ln, err := listenUnixSocket(*socket)
		if err != nil {
			log.Fatal(err)
		}
		log.Fatal(s.serveFastUnix(ln, s.siteHandler()))
	}
	logger := zerolog.New(os.Stderr).Level(zerolog.WarnLevel)
	rules, err := ingress.ParseIngress(&config.Configuration{Ingress: []config.UnvalidatedIngressRule{{Service: "unix:" + *socket}}})
	if err != nil {
		log.Fatal(err)
	}
	var site *Server
	if *mode == "fused" {
		site = privateSite(*state)
		rules.Rules[0].Service = localSite{OriginService: rules.Rules[0].Service, handler: site.siteHandler()}
	}
	shutdown := make(chan struct{})
	if err := rules.StartOrigins(&logger, shutdown); err != nil {
		log.Fatal(err)
	}
	origin := proxy.NewOriginProxy(rules, nil, nil, flow.NewLimiter(0), &logger)
	handler := connection.NewHTTP2Connection(nil, labOrchestrator{origin: origin}, nil, connection.NewObserver(&logger), 0, nil, &logger)
	ca, err := os.ReadFile(filepath.Join(*certdir, "ca.pem"))
	if err != nil {
		log.Fatal(err)
	}
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(ca) {
		log.Fatal("invalid bench CA")
	}
	mux := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// No control-stream, configuration, TCP, websocket, or operator mutations in the lab.
		if r.ProtoMajor != 2 || r.Header.Get(connection.InternalUpgradeHeader) != "" || r.Header.Get(connection.InternalTCPProxySrcHeader) != "" || (strings.HasPrefix(r.URL.Path, "/api/operator/") && r.URL.Path != "/api/operator/ping") {
			http.Error(w, "outside benchmark scope", http.StatusForbidden)
			return
		}
		handler.ServeHTTP(w, r)
	})
	srv := &http.Server{Handler: mux, TLSConfig: &tls.Config{MinVersion: tls.VersionTLS13, ClientAuth: tls.RequireAndVerifyClientCert, ClientCAs: roots}, ReadHeaderTimeout: 3 * time.Second, ReadTimeout: 8 * time.Second, WriteTimeout: 15 * time.Second}
	if site != nil {
		srv.ConnState = site.connState
		if *directAddr != "" {
			handler := site.siteHandler()
			direct := newEchoHTTPServer(*directAddr, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.HasPrefix(r.URL.Path, "/api/operator/") && r.URL.Path != "/api/operator/ping" {
					http.Error(w, "outside benchmark scope", http.StatusForbidden)
					return
				}
				handler.ServeHTTP(w, r)
			}), site)
			direct.TLSConfig = srv.TLSConfig.Clone()
			go func() {
				log.Fatal(direct.ListenAndServeTLS(filepath.Join(*certdir, "server.pem"), filepath.Join(*certdir, "server.key")))
			}()
		}
	}
	srv.HTTP2 = &http.HTTP2Config{MaxConcurrentStreams: connection.MaxConcurrentStreams}
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Fprintln(os.Stderr, "ready", *mode, ln.Addr())
	log.Fatal(srv.ServeTLS(ln, filepath.Join(*certdir, "server.pem"), filepath.Join(*certdir, "server.key")))
}
