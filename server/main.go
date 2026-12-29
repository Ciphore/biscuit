package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	_ "net/http/pprof"
	"net/textproto"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

//go:embed static
var embedded embed.FS

const presenceWindow = 90 * time.Second

type Server struct {
	started time.Time
	device  DeviceInfo

	sampleMu     sync.Mutex
	lastCPU      map[string]cpuSample
	lastCPUTime  time.Time
	lastNet      map[string]netSample
	lastNetTime  time.Time
	storageMu    sync.Mutex
	storageCache []MountInfo
	storageAt    time.Time

	refreshMu         sync.Mutex
	snapshotMu        sync.RWMutex
	snapshot          []byte
	snapshotGzip      []byte
	snapshotPulse     []byte
	snapshotPulseGzip []byte
	sampledStats      Stats
	fullSnapshotAt    time.Time
	lastFullDemand    atomic.Int64
	fullRefreshActive atomic.Bool

	page        []byte
	pageGzip    []byte
	pageBrotli  []byte
	pageETag    string
	story       []byte
	storyGzip   []byte
	storyBrotli []byte
	storyETag   string
	robots      []byte
	robotsETag  string
	sitemap     []byte
	sitemapETag string
	favicon     []byte
	faviconETag string
	ogPNG       []byte
	ogPNGETag   string

	visitsMu       sync.Mutex
	visits         visitorFile
	visitPath      string
	visitsDirty    bool
	activeMu       sync.Mutex
	activeVisitors map[string]time.Time

	ringMu        sync.Mutex
	ring          RingState
	ringDevice    string
	ringBackend   string
	ringSysfsRoot string
	ringI2C       *os.File
	ringI2CValues [37]byte
	ringI2CValid  bool
	ringStatePath string
	ringRate      map[string]time.Time
	ringGlobal    time.Time
	ringSupported bool
	ringWriteMu   sync.Mutex
	buttonMu      sync.Mutex
	buttonSeen    map[int]time.Time

	operatorToken string
	startCommand  string

	runtimeMu         sync.Mutex
	runtime           runtimeState
	runtimePath       string
	runtimeDirty      bool
	crashPath         string
	requestsTotal     atomic.Uint64
	activeConns       atomic.Int64
	lastReqCount      uint64
	lastReqTime       time.Time
	currentReqsPerSec float64
}

type DeviceInfo struct {
	Model       string `json:"model"`
	Product     string `json:"product"`
	Build       string `json:"build"`
	ABI         string `json:"abi"`
	Kernel      string `json:"kernel"`
	BootSlot    string `json:"bootSlot"`
	Unlocked    bool   `json:"unlocked"`
	Rooted      bool   `json:"rooted"`
	FireOS      string `json:"fireOS"`
	AmazonOTA   string `json:"amazonOTA"`
	DeviceClass string `json:"deviceClass"`
}

type CPUInfo struct {
	Cores           int       `json:"cores"`
	OverallPercent  float64   `json:"overallPercent"`
	PerCorePercent  []float64 `json:"perCorePercent"`
	FrequenciesMHz  []int     `json:"frequenciesMHz"`
	MaxFrequencyMHz int       `json:"maxFrequencyMHz"`
	LoadAvg         []float64 `json:"loadAvg"`
	Sampled         bool      `json:"sampled,omitempty"`
}

type MemoryInfo struct {
	TotalKB     uint64  `json:"totalKB"`
	FreeKB      uint64  `json:"freeKB,omitempty"`
	AvailableKB uint64  `json:"availableKB"`
	BuffersKB   uint64  `json:"buffersKB"`
	CachedKB    uint64  `json:"cachedKB"`
	UsedKB      uint64  `json:"usedKB,omitempty"`
	UsedPercent float64 `json:"usedPercent"`
}

type MountInfo struct {
	Path       string  `json:"path"`
	Device     string  `json:"device"`
	FSType     string  `json:"fsType"`
	ReadOnly   bool    `json:"readOnly"`
	TotalBytes uint64  `json:"totalBytes"`
	UsedBytes  uint64  `json:"usedBytes"`
	AvailBytes uint64  `json:"availBytes"`
	UsePercent float64 `json:"usePercent"`
}

type ThermalZone struct {
	Name    string  `json:"name,omitempty"`
	Type    string  `json:"type"`
	Celsius float64 `json:"celsius"`
}

type NetworkInterface struct {
	Name       string   `json:"name"`
	State      string   `json:"state"`
	Addresses  []string `json:"addresses"`
	RXBytes    uint64   `json:"rxBytes"`
	TXBytes    uint64   `json:"txBytes"`
	RXPackets  uint64   `json:"rxPackets"`
	TXPackets  uint64   `json:"txPackets"`
	RXBytesSec float64  `json:"rxBytesSec"`
	TXBytesSec float64  `json:"txBytesSec"`
}

type NetworkInfo struct {
	Interfaces []NetworkInterface `json:"interfaces,omitempty"`
	RXBytesSec float64            `json:"rxBytesSec"`
	TXBytesSec float64            `json:"txBytesSec"`
}

type VisitorView struct {
	Browser   string    `json:"browser"`
	Address   string    `json:"address"`
	FirstSeen time.Time `json:"firstSeen"`
	LastSeen  time.Time `json:"lastSeen"`
	Count     uint64    `json:"count"`
}

type VisitorStats struct {
	TotalVisits    uint64        `json:"totalVisits"`
	UniqueVisitors int           `json:"uniqueVisitors"`
	ActiveVisitors int           `json:"activeVisitors"`
	Recent         []VisitorView `json:"recent,omitempty"`
	Notice         string        `json:"notice,omitempty"`
}

type RingState struct {
	Color          string    `json:"color"`
	SecondaryColor string    `json:"secondaryColor,omitempty"`
	Pattern        string    `json:"pattern"`
	Brightness     int       `json:"brightness,omitempty"`
	Speed          float64   `json:"speed,omitempty"`
	Direction      string    `json:"direction,omitempty"`
	SetBy          string    `json:"setBy,omitempty"`
	UpdatedAt      time.Time `json:"updatedAt"`
	Changes        uint64    `json:"changes"`
	Supported      bool      `json:"supported"`
}

type RingOptions struct {
	SecondaryColor string
	Brightness     int
	Speed          float64
	Direction      string
}

type Stats struct {
	Timestamp           time.Time     `json:"timestamp"`
	UptimeSeconds       float64       `json:"uptimeSeconds,omitempty"`
	ServerUptimeSeconds float64       `json:"serverUptimeSeconds,omitempty"`
	Device              DeviceInfo    `json:"device"`
	CPU                 CPUInfo       `json:"cpu"`
	Memory              MemoryInfo    `json:"memory"`
	Storage             []MountInfo   `json:"storage"`
	Thermal             []ThermalZone `json:"thermal"`
	Network             NetworkInfo   `json:"network"`
	Visitors            VisitorStats  `json:"visitors"`
	Ring                RingState     `json:"ring"`
	Runtime             RuntimeStats  `json:"runtime"`
	HTTP                HTTPLoad      `json:"http"`
}

type cpuSample struct {
	user, nice, system, idle, iowait, irq, softirq, steal uint64
}

func (c cpuSample) total() uint64 {
	return c.user + c.nice + c.system + c.idle + c.iowait + c.irq + c.softirq + c.steal
}

func (c cpuSample) idleAll() uint64 {
	return c.idle + c.iowait
}

type netSample struct {
	rxBytes, txBytes, rxPackets, txPackets uint64
}

type storedVisitor struct {
	ID        string    `json:"id"`
	Address   string    `json:"address"`
	Browser   string    `json:"browser"`
	FirstSeen time.Time `json:"firstSeen"`
	LastSeen  time.Time `json:"lastSeen"`
	Count     uint64    `json:"count"`
}

type visitorFile struct {
	TotalVisits uint64                   `json:"totalVisits"`
	Unique      map[string]storedVisitor `json:"unique"`
	Recent      []storedVisitor          `json:"recent"`
}

type runtimeState struct {
	ServerStarts            uint64    `json:"serverStarts"`
	LastStartedAt           time.Time `json:"lastStartedAt"`
	CleanShutdownAt         time.Time `json:"cleanShutdownAt"`
	LastCrashAt             time.Time `json:"lastCrashAt"`
	LastCrashExitStatus     int       `json:"lastCrashExitStatus"`
	CrashCount              uint64    `json:"crashCount"`
	PeakActiveVisitors      int       `json:"peakActiveVisitors"`
	PeakActiveVisitorsAt    time.Time `json:"peakActiveVisitorsAt"`
	PeakConnections         int64     `json:"peakConnections"`
	PeakConnectionsAt       time.Time `json:"peakConnectionsAt"`
	PeakRequestsPerSecond   float64   `json:"peakRequestsPerSecond"`
	PeakRequestsPerSecondAt time.Time `json:"peakRequestsPerSecondAt"`
}

type RuntimeStats struct {
	ServerStarts            uint64    `json:"serverStarts"`
	LastStartedAt           time.Time `json:"lastStartedAt"`
	LastCrashAt             time.Time `json:"lastCrashAt"`
	LastCrashExitStatus     int       `json:"lastCrashExitStatus"`
	CrashCount              uint64    `json:"crashCount"`
	SecondsSinceLastCrash   float64   `json:"secondsSinceLastCrash"`
	PeakActiveVisitors      int       `json:"peakActiveVisitors"`
	PeakActiveVisitorsAt    time.Time `json:"peakActiveVisitorsAt"`
	PeakConnections         int64     `json:"peakConnections"`
	PeakConnectionsAt       time.Time `json:"peakConnectionsAt"`
	PeakRequestsPerSecond   float64   `json:"peakRequestsPerSecond"`
	PeakRequestsPerSecondAt time.Time `json:"peakRequestsPerSecondAt"`
}

type HTTPLoad struct {
	RequestsTotal     uint64  `json:"requestsTotal,omitempty"`
	RequestsPerSecond float64 `json:"requestsPerSecond"`
	ActiveConnections int64   `json:"activeConnections,omitempty"`
}

type StorageUsage struct {
	Path       string  `json:"path"`
	UsePercent float64 `json:"usePercent"`
}

type Pulse struct {
	Timestamp time.Time      `json:"timestamp"`
	CPU       CPUInfo        `json:"cpu"`
	Memory    MemoryInfo     `json:"memory"`
	Storage   []StorageUsage `json:"storage"`
	Thermal   []ThermalZone  `json:"thermal"`
	Network   NetworkInfo    `json:"network"`
	Visitors  VisitorStats   `json:"visitors"`
	Ring      RingState      `json:"ring"`
	Runtime   RuntimeStats   `json:"runtime"`
	HTTP      HTTPLoad       `json:"http"`
}

type crashRecord struct {
	At         time.Time `json:"at"`
	ExitStatus int       `json:"exitStatus"`
}

func (s *Server) instrument(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.requestsTotal.Add(1)
		w.Header()["Date"] = nil
		next.ServeHTTP(w, r)
	})
}

func (s *Server) noteConnectionOpened() {
	active := s.activeConns.Add(1)
	s.runtimeMu.Lock()
	if active > s.runtime.PeakConnections {
		s.runtime.PeakConnections = active
		s.runtime.PeakConnectionsAt = time.Now().UTC()
		s.runtimeDirty = true
	}
	s.runtimeMu.Unlock()
}

func (s *Server) connState(_ net.Conn, state http.ConnState) {
	switch state {
	case http.StateNew:
		s.noteConnectionOpened()
	case http.StateClosed, http.StateHijacked:
		s.activeConns.Add(-1)
	}
}

func readFastUnixLine(r *bufio.Reader) ([]byte, error) {
	line, err := r.ReadSlice('\n')
	if err != nil {
		return nil, err
	}
	line = line[:len(line)-1]
	if len(line) != 0 && line[len(line)-1] == '\r' {
		line = line[:len(line)-1]
	}
	return line, nil
}

func readFastUnixRequest(r *bufio.Reader) (*http.Request, error) {
	line, err := readFastUnixLine(r)
	if err != nil {
		return nil, err
	}
	firstSpace := bytes.IndexByte(line, ' ')
	if firstSpace <= 0 {
		return nil, fmt.Errorf("malformed request line")
	}
	secondSpace := bytes.IndexByte(line[firstSpace+1:], ' ')
	if secondSpace <= 0 {
		return nil, fmt.Errorf("malformed request line")
	}
	secondSpace += firstSpace + 1
	method := string(line[:firstSpace])
	target := string(line[firstSpace+1 : secondSpace])
	if !bytes.Equal(line[secondSpace+1:], []byte("HTTP/1.1")) && !bytes.Equal(line[secondSpace+1:], []byte("HTTP/1.0")) {
		return nil, fmt.Errorf("unsupported request protocol")
	}

	header := make(http.Header, 8)
	host := ""
	contentLength := int64(0)
	closeAfter := false
	for i := 0; i < 64; i++ {
		line, err = readFastUnixLine(r)
		if err != nil {
			return nil, err
		}
		if len(line) == 0 {
			break
		}
		colon := bytes.IndexByte(line, ':')
		if colon <= 0 {
			return nil, fmt.Errorf("malformed request header")
		}
		name := textproto.CanonicalMIMEHeaderKey(string(line[:colon]))
		value := string(bytes.TrimSpace(line[colon+1:]))
		header[name] = append(header[name], value)
		switch name {
		case "Host":
			host = value
		case "Content-Length":
			n, err := strconv.ParseInt(value, 10, 64)
			if err != nil || n < 0 || n > 1<<20 {
				return nil, fmt.Errorf("invalid content length")
			}
			contentLength = n
		case "Connection":
			if strings.EqualFold(value, "close") {
				closeAfter = true
			}
		}
	}

	var body []byte
	if contentLength > 0 {
		body = make([]byte, contentLength)
		if _, err := io.ReadFull(r, body); err != nil {
			return nil, err
		}
	}
	parsedURL, err := url.ParseRequestURI(target)
	if err != nil {
		return nil, err
	}
	var requestBody io.ReadCloser = http.NoBody
	if len(body) != 0 {
		requestBody = io.NopCloser(bytes.NewReader(body))
	}
	return &http.Request{
		Method:        method,
		URL:           parsedURL,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        header,
		Body:          requestBody,
		ContentLength: contentLength,
		Host:          host,
		RemoteAddr:    "@",
		RequestURI:    target,
		Close:         closeAfter,
	}, nil
}

type fastUnixResponseWriter struct {
	w           *bufio.Writer
	header      http.Header
	status      int
	wroteHeader bool
	headersSent bool
	chunked     bool
	headOnly    bool
	closeAfter  bool
}

func newFastUnixResponseWriter(w *bufio.Writer, headOnly bool) *fastUnixResponseWriter {
	return &fastUnixResponseWriter{
		w:        w,
		header:   make(http.Header, 8),
		status:   http.StatusOK,
		headOnly: headOnly,
	}
}

func (w *fastUnixResponseWriter) Header() http.Header {
	return w.header
}

func (w *fastUnixResponseWriter) WriteHeader(status int) {
	if w.wroteHeader {
		return
	}
	w.status = status
	w.wroteHeader = true
}

func fastUnixResponseNoBody(status int) bool {
	return status >= 100 && status < 200 || status == http.StatusNoContent || status == http.StatusNotModified
}

func writeFastUnixHeaderValue(w *bufio.Writer, name, value string) error {
	if strings.IndexByte(name, '\r') >= 0 || strings.IndexByte(name, '\n') >= 0 || strings.IndexByte(value, '\r') >= 0 || strings.IndexByte(value, '\n') >= 0 {
		return fmt.Errorf("invalid newline in response header")
	}
	if _, err := w.WriteString(name); err != nil {
		return err
	}
	if err := w.WriteByte(':'); err != nil {
		return err
	}
	if err := w.WriteByte(' '); err != nil {
		return err
	}
	if _, err := w.WriteString(value); err != nil {
		return err
	}
	_, err := w.WriteString("\r\n")
	return err
}

func (w *fastUnixResponseWriter) sendHeaders() error {
	if w.headersSent {
		return nil
	}
	w.headersSent = true
	if _, err := w.w.WriteString("HTTP/1.1 "); err != nil {
		return err
	}
	if _, err := w.w.WriteString(strconv.Itoa(w.status)); err != nil {
		return err
	}
	if err := w.w.WriteByte(' '); err != nil {
		return err
	}
	if _, err := w.w.WriteString(http.StatusText(w.status)); err != nil {
		return err
	}
	if _, err := w.w.WriteString("\r\n"); err != nil {
		return err
	}
	noBody := fastUnixResponseNoBody(w.status)
	hasLength := w.header.Get("Content-Length") != ""
	if !noBody && !w.headOnly && !hasLength {
		w.chunked = true
		if err := writeFastUnixHeaderValue(w.w, "Transfer-Encoding", "chunked"); err != nil {
			return err
		}
	}
	if w.closeAfter {
		if err := writeFastUnixHeaderValue(w.w, "Connection", "close"); err != nil {
			return err
		}
	}
	for name, values := range w.header {
		if strings.EqualFold(name, "Transfer-Encoding") {
			continue
		}
		for _, value := range values {
			if err := writeFastUnixHeaderValue(w.w, name, value); err != nil {
				return err
			}
		}
	}
	_, err := w.w.WriteString("\r\n")
	return err
}

func (w *fastUnixResponseWriter) Write(p []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if err := w.sendHeaders(); err != nil {
		return 0, err
	}
	if w.headOnly || fastUnixResponseNoBody(w.status) {
		return len(p), nil
	}
	if w.chunked {
		if _, err := w.w.WriteString(strconv.FormatInt(int64(len(p)), 16)); err != nil {
			return 0, err
		}
		if _, err := w.w.WriteString("\r\n"); err != nil {
			return 0, err
		}
		if _, err := w.w.Write(p); err != nil {
			return 0, err
		}
		if _, err := w.w.WriteString("\r\n"); err != nil {
			return 0, err
		}
		return len(p), nil
	}
	n, err := w.w.Write(p)
	return n, err
}

func (w *fastUnixResponseWriter) finish() error {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if err := w.sendHeaders(); err != nil {
		return err
	}
	if w.chunked {
		_, err := w.w.WriteString("0\r\n\r\n")
		return err
	}
	return nil
}

func (s *Server) serveFastUnix(listener net.Listener, handler http.Handler) error {
	for {
		conn, err := listener.Accept()
		if err != nil {
			return err
		}
		s.noteConnectionOpened()
		go s.serveFastUnixConn(conn, handler)
	}
}

func (s *Server) serveFastUnixConn(conn net.Conn, handler http.Handler) {
	defer func() {
		if recovered := recover(); recovered != nil {
			log.Printf("fast unix handler panic: %v", recovered)
		}
		s.activeConns.Add(-1)
		_ = conn.Close()
	}()
	reader := bufio.NewReaderSize(conn, 8192)
	writer := bufio.NewWriterSize(conn, 8192)
	for {
		req, err := readFastUnixRequest(reader)
		if err != nil {
			return
		}
		response := newFastUnixResponseWriter(writer, req.Method == http.MethodHead)
		response.closeAfter = req.Close
		handler.ServeHTTP(response, req)
		if err := response.finish(); err != nil {
			return
		}
		if err := writer.Flush(); err != nil {
			return
		}
		if req.Close {
			return
		}
	}
}

func (s *Server) loadRuntimeState() {
	if s.runtimePath == "" {
		return
	}
	raw, err := os.ReadFile(s.runtimePath)
	if err != nil {
		return
	}
	var state runtimeState
	if err := json.Unmarshal(raw, &state); err != nil {
		return
	}
	s.runtimeMu.Lock()
	s.runtime = state
	s.runtimeMu.Unlock()
}

func (s *Server) consumeCrashRecord() {
	if s.crashPath == "" {
		return
	}
	raw, err := os.ReadFile(s.crashPath)
	if err != nil {
		return
	}
	var rec crashRecord
	if err := json.Unmarshal(raw, &rec); err != nil {
		rec = crashRecord{}
	}
	if rec.At.IsZero() {
		if info, err := os.Stat(s.crashPath); err == nil {
			rec.At = info.ModTime().UTC()
		} else {
			rec.At = time.Now().UTC()
		}
	}
	s.runtimeMu.Lock()
	s.runtime.LastCrashAt = rec.At.UTC()
	s.runtime.LastCrashExitStatus = rec.ExitStatus
	s.runtime.CrashCount++
	s.runtimeDirty = true
	s.runtimeMu.Unlock()
	_ = os.Remove(s.crashPath)
}

func (s *Server) noteServerStart() {
	s.runtimeMu.Lock()
	s.runtime.ServerStarts++
	s.runtime.LastStartedAt = time.Now().UTC()
	s.runtimeDirty = true
	s.runtimeMu.Unlock()
	s.flushRuntime()
}

func (s *Server) flushRuntime() {
	s.runtimeMu.Lock()
	if !s.runtimeDirty || s.runtimePath == "" {
		s.runtimeMu.Unlock()
		return
	}
	raw, err := json.Marshal(s.runtime)
	if err == nil {
		s.runtimeDirty = false
	}
	s.runtimeMu.Unlock()
	if err != nil || len(raw) == 0 {
		return
	}
	_ = os.MkdirAll(filepath.Dir(s.runtimePath), 0o755)
	tmp := s.runtimePath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err == nil {
		_ = os.Rename(tmp, s.runtimePath)
	}
}

func (s *Server) runtimeStats() RuntimeStats {
	s.runtimeMu.Lock()
	state := s.runtime
	s.runtimeMu.Unlock()
	secondsSinceCrash := -1.0
	if !state.LastCrashAt.IsZero() {
		secondsSinceCrash = time.Since(state.LastCrashAt).Seconds()
		if secondsSinceCrash < 0 {
			secondsSinceCrash = 0
		}
	}
	return RuntimeStats{
		ServerStarts:            state.ServerStarts,
		LastStartedAt:           state.LastStartedAt.Truncate(time.Second),
		LastCrashAt:             state.LastCrashAt.Truncate(time.Second),
		LastCrashExitStatus:     state.LastCrashExitStatus,
		CrashCount:              state.CrashCount,
		SecondsSinceLastCrash:   roundTo(secondsSinceCrash, 0.1),
		PeakActiveVisitors:      state.PeakActiveVisitors,
		PeakActiveVisitorsAt:    state.PeakActiveVisitorsAt.Truncate(time.Second),
		PeakConnections:         state.PeakConnections,
		PeakConnectionsAt:       state.PeakConnectionsAt.Truncate(time.Second),
		PeakRequestsPerSecond:   roundTo(state.PeakRequestsPerSecond, 0.1),
		PeakRequestsPerSecondAt: state.PeakRequestsPerSecondAt.Truncate(time.Second),
	}
}

func (s *Server) noteActiveVisitorPeak(count int) {
	s.runtimeMu.Lock()
	if count > s.runtime.PeakActiveVisitors {
		s.runtime.PeakActiveVisitors = count
		s.runtime.PeakActiveVisitorsAt = time.Now().UTC()
		s.runtimeDirty = true
	}
	s.runtimeMu.Unlock()
}

func (s *Server) httpLoad() HTTPLoad {
	total := s.requestsTotal.Load()
	now := time.Now()
	if s.lastReqTime.IsZero() {
		s.lastReqTime = now
		s.lastReqCount = total
		return HTTPLoad{RequestsTotal: total, ActiveConnections: s.activeConns.Load()}
	}
	elapsed := now.Sub(s.lastReqTime).Seconds()
	if elapsed <= 0 {
		return HTTPLoad{RequestsTotal: total, RequestsPerSecond: s.currentReqsPerSec, ActiveConnections: s.activeConns.Load()}
	}
	delta := total - s.lastReqCount
	rps := float64(delta) / elapsed
	s.lastReqCount = total
	s.lastReqTime = now
	s.currentReqsPerSec = rps
	if delta > 0 {
		s.runtimeMu.Lock()
		if rps > s.runtime.PeakRequestsPerSecond {
			s.runtime.PeakRequestsPerSecond = rps
			s.runtime.PeakRequestsPerSecondAt = now.UTC()
			s.runtimeDirty = true
		}
		s.runtimeMu.Unlock()
	}
	return HTTPLoad{RequestsTotal: total, RequestsPerSecond: roundTo(rps, 0.1), ActiveConnections: s.activeConns.Load()}
}

func newEchoHTTPServer(addr string, handler http.Handler, s *Server) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout:       6 * time.Second,
		WriteTimeout:      15 * time.Second,
		IdleTimeout:       25 * time.Second,
		MaxHeaderBytes:    16 << 10,
		ConnState:         s.connState,
	}
}

func (s *Server) siteHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/build-story.html", s.handleBuildStory)
	mux.HandleFunc("/robots.txt", func(w http.ResponseWriter, r *http.Request) {
		serveStaticAsset(w, r, s.robots, s.robotsETag, "text/plain; charset=utf-8", "public, max-age=3600")
	})
	mux.HandleFunc("/sitemap.xml", func(w http.ResponseWriter, r *http.Request) {
		serveStaticAsset(w, r, s.sitemap, s.sitemapETag, "application/xml; charset=utf-8", "public, max-age=3600")
	})
	mux.HandleFunc("/favicon.svg", func(w http.ResponseWriter, r *http.Request) {
		serveStaticAsset(w, r, s.favicon, s.faviconETag, "image/svg+xml", "public, max-age=86400")
	})
	mux.HandleFunc("/og.png", func(w http.ResponseWriter, r *http.Request) {
		serveStaticAsset(w, r, s.ogPNG, s.ogPNGETag, "image/png", "public, max-age=86400")
	})
	mux.HandleFunc("/", s.handleIndex)
	mux.HandleFunc("/api/stats", s.handleStats)
	mux.HandleFunc("/api/pulse", s.handlePulse)
	mux.HandleFunc("/api/pulse-public", s.handlePulsePublic)
	mux.HandleFunc("/api/ping", s.handlePing)
	mux.HandleFunc("/api/leave", s.handleLeave)
	mux.HandleFunc("/api/visit", s.handleVisitBeacon)
	mux.HandleFunc("/api/ring", s.handleRing)
	mux.HandleFunc("/api/operator/", s.handleOperator)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.Header().Set("Content-Length", "3")
		_, _ = io.WriteString(w, "ok\n")
	})
	return s.instrument(mux)
}

func main() {
	addr := getenv("ECHO_SITE_ADDR", ":8081")
	visitPath := getenv("ECHO_SITE_VISITS", "/data/local/echo-site-visitors.json")
	ringStatePath := getenv("ECHO_SITE_RING_STATE", "/data/local/echo-site-ring.json")
	operatorPath := getenv("ECHO_SITE_OPERATOR_KEY", "/data/local/echo-site-operator.key")
	runtimePath := getenv("ECHO_SITE_RUNTIME_STATE", "/data/local/echo-site-runtime.json")
	crashPath := getenv("ECHO_SITE_CRASH_RECORD", "/data/local/echo-site-crash.json")

	s := newServer(visitPath, ringStatePath, operatorPath, runtimePath, crashPath)
	server := newEchoHTTPServer(addr, s.siteHandler(), s)

	if getenv("ECHO_SITE_PPROF", "0") == "1" {
		go func() {
			log.Printf("pprof listening on 127.0.0.1:6060")
			_ = http.ListenAndServe("127.0.0.1:6060", nil)
		}()
	}

	tcpListener, err := net.Listen("tcp", addr)
	if err != nil {
		log.Fatalf("listen tcp %s: %v", addr, err)
	}
	unixPath := getenv("ECHO_SITE_UNIX_SOCKET", "/data/local/echo-site.sock")
	unixListener, err := listenUnixSocket(unixPath)
	if err != nil {
		_ = tcpListener.Close()
		log.Fatalf("listen unix %s: %v", unixPath, err)
	}

	errCh := make(chan error, 3)
	go func() { errCh <- server.Serve(tcpListener) }()
	go func() { errCh <- s.serveFastUnix(unixListener, server.Handler) }()
	httpsAddr := getenv("ECHO_SITE_HTTPS_ADDR", "")
	if httpsAddr != "" {
		certPath := getenv("ECHO_SITE_TLS_CERT", "/data/local/echo-site-tls/fullchain.pem")
		keyPath := getenv("ECHO_SITE_TLS_KEY", "/data/local/echo-site-tls/privkey.pem")
		if certPath == "" || keyPath == "" {
			_ = tcpListener.Close()
			_ = unixListener.Close()
			log.Fatalf("https listener enabled without both certificate and key paths")
		}
		httpsListener, err := net.Listen("tcp", httpsAddr)
		if err != nil {
			_ = tcpListener.Close()
			_ = unixListener.Close()
			log.Fatalf("listen tcp %s: %v", httpsAddr, err)
		}
		httpsServer := newEchoHTTPServer(httpsAddr, server.Handler, s)
		go func() { errCh <- httpsServer.ServeTLS(httpsListener, certPath, keyPath) }()
		log.Printf("echo-site https listening on %s", httpsAddr)
	}
	log.Printf("echo-site listening on %s and unix:%s", addr, unixPath)
	log.Fatal(<-errCh)
}

func listenUnixSocket(path string) (net.Listener, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	listener, err := net.Listen("unix", path)
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(path, 0o660); err != nil {
		_ = listener.Close()
		return nil, err
	}
	return listener, nil
}

func newServer(visitPath, ringStatePath, operatorPath, runtimePath, crashPath string) *Server {
	page, err := embedded.ReadFile("static/index.html")
	if err != nil {
		log.Fatalf("embedded page missing: %v", err)
	}
	pageHash := sha256.Sum256(page)
	s := &Server{
		started:        time.Now(),
		visitPath:      visitPath,
		device:         readDeviceInfo(),
		visits:         visitorFile{Unique: map[string]storedVisitor{}},
		activeVisitors: map[string]time.Time{},
		page:           page,
		pageGzip:       gzipBytesLevel(page, gzip.BestCompression),
		pageBrotli:     loadEmbeddedFile("static/index.html.br"),
		pageETag:       `"` + hex.EncodeToString(pageHash[:]) + `"`,
		ringDevice:     getenv("ECHO_SITE_RING_DEVICE", "/sys/bus/i2c/devices/0-003f/frame"),
		ringStatePath:  ringStatePath,
		ringRate:       map[string]time.Time{},
		buttonSeen:     map[int]time.Time{},
		operatorToken:  loadOperatorToken(operatorPath),
		startCommand:   getenv("ECHO_SITE_RESTART_CMD", "setsid /data/local/start-echo-site.sh"),
		runtimePath:    runtimePath,
		crashPath:      crashPath,
		lastReqTime:    time.Now(),
	}
	story, err := embedded.ReadFile("static/build-story.html")
	if err != nil {
		log.Fatalf("embedded build story missing: %v", err)
	}
	storyHash := sha256.Sum256(story)
	s.story = story
	s.storyGzip = gzipBytesLevel(story, gzip.BestCompression)
	s.storyBrotli = loadEmbeddedFile("static/build-story.html.br")
	s.storyETag = `"` + hex.EncodeToString(storyHash[:]) + `"`
	s.robots, s.robotsETag = loadEmbeddedAssetWithETag("static/robots.txt")
	s.sitemap, s.sitemapETag = loadEmbeddedAssetWithETag("static/sitemap.xml")
	s.favicon, s.faviconETag = loadEmbeddedAssetWithETag("static/favicon.svg")
	s.ogPNG, s.ogPNGETag = loadEmbeddedAssetWithETag("static/og.png")
	if _, err := os.Stat(s.ringDevice); err == nil {
		s.ringSupported = true
		s.ringBackend = "frame"
	} else if f, err := openMainlineRingI2C(getenv("ECHO_SITE_RING_I2C", "/dev/i2c-0")); err == nil {
		s.ringSupported = true
		s.ringBackend = "i2c"
		s.ringI2C = f
	} else if root := getenv("ECHO_SITE_RING_LEDS", "/sys/class/leds"); mainlineRingSysfsAvailable(root) {
		s.ringSupported = true
		s.ringBackend = "sysfs"
		s.ringSysfsRoot = root
	}
	if s.ringSupported && s.ringBackend == "frame" && getenv("ECHO_SITE_RING_EXCLUSIVE", "1") != "0" {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		_ = exec.CommandContext(ctx, "/system/bin/setprop", "ctl.stop", "ledcontroller").Run()
		cancel()
	}
	s.loadRuntimeState()
	s.consumeCrashRecord()
	s.noteServerStart()
	s.loadVisits()
	s.loadRingState()
	if s.ringSupported {
		if s.ring.Color != "" {
			if frame, ok := ringFrame(s.ring.Color); ok {
				_ = s.writeRawRingFrame(frame)
			}
		}
		go s.ringEffectLoop()
		go s.buttonLoop("/dev/input/event1")
		go s.buttonLoop("/dev/input/event2")
	}
	cpu, _ := readCPUSamples()
	s.lastCPU = cpu
	s.lastCPUTime = time.Now()
	netdev, _ := readNetSamples()
	s.lastNet = netdev
	s.lastNetTime = time.Now()
	s.refreshSnapshot()
	s.refreshFullSnapshot()
	go s.snapshotLoop()
	go s.fullSnapshotLoop()
	go s.persistenceLoop()
	go s.signalLoop()
	return s
}

func (s *Server) snapshotLoop() {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		s.refreshSnapshot()
	}
}

func (s *Server) fullSnapshotLoop() {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		demand := s.lastFullDemand.Load()
		if demand == 0 || time.Since(time.Unix(0, demand)) > 45*time.Second {
			continue
		}
		if s.fullRefreshActive.CompareAndSwap(false, true) {
			s.refreshFullSnapshot()
			s.fullRefreshActive.Store(false)
		}
	}
}

func (s *Server) noteFullStatsDemand() {
	s.lastFullDemand.Store(time.Now().UnixNano())
	s.snapshotMu.RLock()
	stale := time.Since(s.fullSnapshotAt) > 10*time.Second
	s.snapshotMu.RUnlock()
	if stale && s.fullRefreshActive.CompareAndSwap(false, true) {
		go func() {
			s.refreshFullSnapshot()
			s.fullRefreshActive.Store(false)
		}()
	}
}

func (s *Server) refreshSnapshot() {
	s.refreshMu.Lock()
	defer s.refreshMu.Unlock()
	stats := s.collectFastStats()
	pulse := pulseFromStats(stats)
	pulseRaw, err := json.Marshal(pulse)
	if err != nil {
		return
	}
	gz := gzipBytes(pulseRaw)
	s.snapshotMu.Lock()
	s.snapshotPulse = pulseRaw
	s.snapshotPulseGzip = gz
	s.sampledStats = stats
	s.snapshotMu.Unlock()
}

func (s *Server) refreshFullSnapshot() {
	// Use the same counter interval as the pulse. Taking a second CPU,
	// network or HTTP sample here would reset the fast sampler's baseline.
	s.snapshotMu.RLock()
	stats := s.sampledStats
	s.snapshotMu.RUnlock()
	stats.Storage = readStorageInfo()
	raw, err := json.Marshal(stats)
	if err != nil {
		return
	}
	gz := gzipBytes(raw)
	s.snapshotMu.Lock()
	s.snapshot = raw
	s.snapshotGzip = gz
	s.fullSnapshotAt = time.Now()
	s.snapshotMu.Unlock()
}

func pulseFromStats(stats Stats) Pulse {
	visitors := stats.Visitors
	visitors.Recent = nil
	visitors.Notice = ""
	thermal := append([]ThermalZone(nil), stats.Thermal...)
	cpu := stats.CPU
	cpu.PerCorePercent = append([]float64(nil), cpu.PerCorePercent...)
	cpu.LoadAvg = append([]float64(nil), cpu.LoadAvg...)
	cpu.OverallPercent = roundTo(cpu.OverallPercent, 0.1)
	for i := range cpu.PerCorePercent {
		cpu.PerCorePercent[i] = roundTo(cpu.PerCorePercent[i], 0.1)
	}
	for i := range cpu.LoadAvg {
		cpu.LoadAvg[i] = roundTo(cpu.LoadAvg[i], 0.01)
	}
	stats.Memory.UsedPercent = roundTo(stats.Memory.UsedPercent, 0.1)
	stats.Network.RXBytesSec = roundTo(stats.Network.RXBytesSec, 1)
	http := stats.HTTP
	http.RequestsTotal = 0
	http.ActiveConnections = 0
	stats.Network.TXBytesSec = roundTo(stats.Network.TXBytesSec, 1)
	memory := stats.Memory
	memory.FreeKB = 0
	memory.UsedKB = 0
	cpu.Sampled = false
	ring := stats.Ring
	ring.SetBy = ""
	for i := range thermal {
		thermal[i].Name = ""
		thermal[i].Celsius = roundTo(thermal[i].Celsius, 0.1)
	}
	storage := make([]StorageUsage, 0, len(stats.Storage))
	for _, mount := range stats.Storage {
		if mount.TotalBytes == 0 {
			continue
		}
		storage = append(storage, StorageUsage{Path: mount.Path, UsePercent: roundTo(mount.UsePercent, 0.1)})
	}
	return Pulse{
		Timestamp: stats.Timestamp.Truncate(time.Second),
		CPU:       cpu,
		Memory:    memory,
		Storage:   storage,
		Thermal:   thermal,
		Network:   stats.Network,
		Visitors:  visitors,
		Ring:      ring,
		Runtime:   stats.Runtime,
		HTTP:      http,
	}
}

func roundTo(value, quantum float64) float64 {
	if quantum <= 0 {
		return value
	}
	rounded := math.Round(value/quantum) * quantum
	decimals := int(math.Ceil(-math.Log10(quantum)))
	if decimals >= 0 && decimals <= 6 {
		rounded, _ = strconv.ParseFloat(strconv.FormatFloat(rounded, 'f', decimals, 64), 64)
	}
	return rounded
}

func (s *Server) handleBuildStory(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=60")
	w.Header().Set("ETag", s.storyETag)
	w.Header().Set("Vary", "Accept-Encoding")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Header.Get("If-None-Match") == s.storyETag {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	if acceptsEncoding(r, "br") && len(s.storyBrotli) > 0 {
		w.Header().Set("Content-Encoding", "br")
		w.Header().Set("Content-Length", strconv.Itoa(len(s.storyBrotli)))
		_, _ = w.Write(s.storyBrotli)
		return
	}
	if acceptsGzip(r) && len(s.storyGzip) > 0 {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Set("Content-Length", strconv.Itoa(len(s.storyGzip)))
		_, _ = w.Write(s.storyGzip)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(s.story)))
	_, _ = w.Write(s.story)
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=60")
	w.Header().Set("ETag", s.pageETag)
	w.Header().Set("Vary", "Accept-Encoding")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Header.Get("If-None-Match") == s.pageETag {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	if acceptsEncoding(r, "br") && len(s.pageBrotli) > 0 {
		w.Header().Set("Content-Encoding", "br")
		w.Header().Set("Content-Length", strconv.Itoa(len(s.pageBrotli)))
		_, _ = w.Write(s.pageBrotli)
		return
	}
	if acceptsGzip(r) && len(s.pageGzip) > 0 {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Set("Content-Length", strconv.Itoa(len(s.pageGzip)))
		_, _ = w.Write(s.pageGzip)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(s.page)))
	_, _ = w.Write(s.page)
}

func (s *Server) writePulse(w http.ResponseWriter, r *http.Request, cacheControl string) {
	s.snapshotMu.RLock()
	raw, gz := s.snapshotPulse, s.snapshotPulseGzip
	s.snapshotMu.RUnlock()
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", cacheControl)
	w.Header().Set("Vary", "Accept-Encoding")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if acceptsGzip(r) && len(gz) > 0 {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Set("Content-Length", strconv.Itoa(len(gz)))
		_, _ = w.Write(gz)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(raw)))
	_, _ = w.Write(raw)
}

func (s *Server) handleVisitBeacon(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost && r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET, POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.recordVisit(r)
	s.writePulse(w, r, "no-store")
}

func (s *Server) handlePulse(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.recordPresence(r)
	s.writePulse(w, r, "no-store")
}

func (s *Server) handlePulsePublic(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.writePulse(w, r, "public, max-age=2")
}

func (s *Server) handlePing(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost && r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET, POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.recordPresence(r)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleLeave(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.removePresence(r)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	s.noteFullStatsDemand()
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	s.snapshotMu.RLock()
	raw, gz := s.snapshot, s.snapshotGzip
	s.snapshotMu.RUnlock()
	s.recordPresence(r)
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Vary", "Accept-Encoding")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if acceptsGzip(r) && len(gz) > 0 {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Set("Content-Length", strconv.Itoa(len(gz)))
		_, _ = w.Write(gz)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(raw)))
	_, _ = w.Write(raw)
}

func sanitizeNetworkInfo(info NetworkInfo) NetworkInfo {
	info.Interfaces = nil
	return info
}

func (s *Server) cachedStorageInfo() []MountInfo {
	now := time.Now()
	s.storageMu.Lock()
	defer s.storageMu.Unlock()
	if s.storageCache != nil && now.Sub(s.storageAt) < 30*time.Second {
		return append([]MountInfo(nil), s.storageCache...)
	}
	info := readStorageInfo()
	s.storageCache = append([]MountInfo(nil), info...)
	s.storageAt = now
	return append([]MountInfo(nil), info...)
}

func (s *Server) collectFastStats() Stats {
	return Stats{
		Timestamp:           time.Now().UTC(),
		UptimeSeconds:       readUptime(),
		ServerUptimeSeconds: time.Since(s.started).Seconds(),
		Device:              s.device,
		CPU:                 s.readCPUInfo(),
		Memory:              readMemoryInfo(),
		Storage:             s.cachedStorageInfo(),
		Thermal:             readThermalInfo(),
		Network:             sanitizeNetworkInfo(s.readNetworkInfo()),
		Visitors:            s.visitorStats(),
		Ring:                s.currentRing(),
		Runtime:             s.runtimeStats(),
		HTTP:                s.httpLoad(),
	}
}

func gzipBytes(src []byte) []byte {
	// API snapshots are compressed once and then reused by many requests, so
	// spend a little CPU in the background refresher to save tunnel bandwidth.
	return gzipBytesLevel(src, gzip.BestCompression)
}

var bestGzipCompressor = struct {
	sync.Mutex
	buf bytes.Buffer
	zw  *gzip.Writer
}{}

func gzipBytesLevel(src []byte, level int) []byte {
	if level != gzip.BestCompression {
		var buf bytes.Buffer
		zw, err := gzip.NewWriterLevel(&buf, level)
		if err != nil {
			return nil
		}
		if _, err = zw.Write(src); err != nil {
			_ = zw.Close()
			return nil
		}
		if err = zw.Close(); err != nil {
			return nil
		}
		return buf.Bytes()
	}

	bestGzipCompressor.Lock()
	defer bestGzipCompressor.Unlock()
	if bestGzipCompressor.zw == nil {
		zw, err := gzip.NewWriterLevel(&bestGzipCompressor.buf, level)
		if err != nil {
			return nil
		}
		bestGzipCompressor.zw = zw
	}
	bestGzipCompressor.buf.Reset()
	bestGzipCompressor.zw.Reset(&bestGzipCompressor.buf)
	if _, err := bestGzipCompressor.zw.Write(src); err != nil {
		_ = bestGzipCompressor.zw.Close()
		return nil
	}
	if err := bestGzipCompressor.zw.Close(); err != nil {
		return nil
	}
	return append([]byte(nil), bestGzipCompressor.buf.Bytes()...)
}

func loadEmbeddedFile(name string) []byte {
	b, err := embedded.ReadFile(name)
	if err != nil {
		return nil
	}
	return b
}

func loadEmbeddedAssetWithETag(name string) ([]byte, string) {
	b := loadEmbeddedFile(name)
	if len(b) == 0 {
		return nil, ""
	}
	sum := sha256.Sum256(b)
	return b, `"` + hex.EncodeToString(sum[:]) + `"`
}

func serveStaticAsset(w http.ResponseWriter, r *http.Request, data []byte, etag, contentType, cacheControl string) {
	if len(data) == 0 {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Cache-Control", cacheControl)
	w.Header().Set("ETag", etag)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Header.Get("If-None-Match") == etag {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	if r.Method == http.MethodHead {
		return
	}
	_, _ = w.Write(data)
}

func acceptsEncoding(r *http.Request, encoding string) bool {
	for _, part := range strings.Split(r.Header.Get("Accept-Encoding"), ",") {
		fields := strings.Split(part, ";")
		name := strings.TrimSpace(fields[0])
		if name != encoding && name != "*" {
			continue
		}
		accepted := true
		for _, parameter := range fields[1:] {
			parameter = strings.TrimSpace(parameter)
			if parameter == "q=0" || parameter == "q=0.0" || parameter == "q=0.00" || parameter == "q=0.000" {
				accepted = false
			}
		}
		if accepted {
			return true
		}
	}
	return false
}

func acceptsGzip(r *http.Request) bool {
	return acceptsEncoding(r, "gzip")
}

func readDeviceInfo() DeviceInfo {
	cmdline := readFirst("/proc/cmdline")
	build := getprop("ro.build.version.name")
	fireOS := build
	ota := "disabled locally"
	if build == "" {
		if release := strings.TrimSpace(readFirst("/etc/techo5-release")); release != "" {
			build = release
		} else {
			build = "minimal Linux"
		}
		fireOS = "not running"
		ota = "not present"
	}
	bootSlot := cmdlineValue(cmdline, "androidboot.slot_suffix")
	if bootSlot == "" {
		bootSlot = strings.TrimSpace(readFirst("/run/techo5/slot"))
	}
	return DeviceInfo{
		Model:       emptyDefault(getprop("ro.product.model"), "AEOBC"),
		Product:     emptyDefault(getprop("ro.product.device"), "biscuit_puffin"),
		Build:       build,
		ABI:         emptyDefault(getprop("ro.product.cpu.abi"), "armeabi-v7a"),
		Kernel:      strings.TrimSpace(readFirst("/proc/version")),
		BootSlot:    bootSlot,
		Unlocked:    strings.Contains(cmdline, "androidboot.unlocked_kernel=true"),
		Rooted:      os.Getuid() == 0,
		FireOS:      fireOS,
		AmazonOTA:   ota,
		DeviceClass: "Amazon Echo Dot 2 / RS03QR / biscuit",
	}
}

func getprop(key string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 700*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(ctx, "/system/bin/getprop", key).Output()
	if err != nil {
		ctx2, cancel2 := context.WithTimeout(context.Background(), 700*time.Millisecond)
		defer cancel2()
		out, err = exec.CommandContext(ctx2, "getprop", key).Output()
		if err != nil {
			return ""
		}
	}
	return strings.TrimSpace(string(out))
}

func cmdlineValue(cmdline, key string) string {
	for _, field := range strings.Fields(cmdline) {
		if strings.HasPrefix(field, key+"=") {
			return strings.TrimPrefix(field, key+"=")
		}
	}
	return ""
}

func readCPUSamples() (map[string]cpuSample, error) {
	b, err := os.ReadFile("/proc/stat")
	if err != nil {
		return nil, err
	}
	out := map[string]cpuSample{}
	for _, line := range strings.Split(string(b), "\n") {
		if !strings.HasPrefix(line, "cpu") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 8 {
			continue
		}
		vals := make([]uint64, 8)
		for i := range vals {
			vals[i], _ = strconv.ParseUint(fields[i+1], 10, 64)
		}
		out[fields[0]] = cpuSample{user: vals[0], nice: vals[1], system: vals[2], idle: vals[3], iowait: vals[4], irq: vals[5], softirq: vals[6], steal: vals[7]}
	}
	return out, nil
}

func cpuPercent(prev, cur cpuSample) float64 {
	totalDiff := float64(cur.total() - prev.total())
	idleDiff := float64(cur.idleAll() - prev.idleAll())
	if totalDiff <= 0 {
		return 0
	}
	pct := 100 * (totalDiff - idleDiff) / totalDiff
	if pct < 0 {
		return 0
	}
	if pct > 100 {
		return 100
	}
	return pct
}

func (s *Server) readCPUInfo() CPUInfo {
	cur, err := readCPUSamples()
	if err != nil {
		return CPUInfo{}
	}
	now := time.Now()
	s.sampleMu.Lock()
	prev := s.lastCPU
	elapsed := now.Sub(s.lastCPUTime)
	s.lastCPU = cur
	s.lastCPUTime = now
	s.sampleMu.Unlock()

	sampled := elapsed > 150*time.Millisecond && len(prev) > 0
	info := CPUInfo{LoadAvg: readLoadAvg(), Sampled: sampled}
	if total, ok := cur["cpu"]; ok {
		if sampled {
			info.OverallPercent = cpuPercent(prev["cpu"], total)
		}
	}
	coreNames := make([]string, 0, 8)
	for name := range cur {
		if name != "cpu" && strings.HasPrefix(name, "cpu") {
			coreNames = append(coreNames, name)
		}
	}
	sort.Slice(coreNames, func(i, j int) bool { return cpuNumber(coreNames[i]) < cpuNumber(coreNames[j]) })
	info.Cores = len(coreNames)
	for _, name := range coreNames {
		pct := 0.0
		if sampled {
			pct = cpuPercent(prev[name], cur[name])
		}
		info.PerCorePercent = append(info.PerCorePercent, pct)
	}
	info.FrequenciesMHz, info.MaxFrequencyMHz = readCPUFrequencies(len(coreNames))
	return info
}

func cpuNumber(name string) int {
	n, _ := strconv.Atoi(strings.TrimPrefix(name, "cpu"))
	return n
}

func readCPUFrequencies(cores int) ([]int, int) {
	freqs := make([]int, 0, cores)
	maxFreq := 0
	for i := 0; i < cores; i++ {
		base := fmt.Sprintf("/sys/devices/system/cpu/cpu%d/cpufreq", i)
		freq := int(readIntFile(filepath.Join(base, "scaling_cur_freq")) / 1000)
		if freq > 0 {
			freqs = append(freqs, freq)
		} else {
			freqs = append(freqs, 0)
		}
		maxf := int(readIntFile(filepath.Join(base, "cpuinfo_max_freq")) / 1000)
		if maxf > maxFreq {
			maxFreq = maxf
		}
	}
	return freqs, maxFreq
}

func readLoadAvg() []float64 {
	fields := strings.Fields(readFirst("/proc/loadavg"))
	out := make([]float64, 0, 3)
	for i := 0; i < len(fields) && i < 3; i++ {
		v, _ := strconv.ParseFloat(fields[i], 64)
		out = append(out, v)
	}
	return out
}

func readMemoryInfo() MemoryInfo {
	values := map[string]uint64{}
	for _, line := range strings.Split(readFirst("/proc/meminfo"), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		key := strings.TrimSuffix(fields[0], ":")
		values[key], _ = strconv.ParseUint(fields[1], 10, 64)
	}
	available := values["MemAvailable"]
	if available == 0 {
		available = values["MemFree"] + values["Buffers"] + values["Cached"]
	}
	used := uint64(0)
	if values["MemTotal"] > available {
		used = values["MemTotal"] - available
	}
	pct := 0.0
	if values["MemTotal"] > 0 {
		pct = 100 * float64(used) / float64(values["MemTotal"])
	}
	return MemoryInfo{
		TotalKB: values["MemTotal"], FreeKB: values["MemFree"], AvailableKB: available,
		BuffersKB: values["Buffers"], CachedKB: values["Cached"], UsedKB: used, UsedPercent: pct,
	}
}

func readStorageInfo() []MountInfo {
	mounts := readMountTable()
	paths := []string{"/", "/data", "/cache", "/store"}
	infos := make([]MountInfo, 0, len(paths))
	for _, path := range paths {
		var st syscall.Statfs_t
		if err := syscall.Statfs(path, &st); err != nil {
			continue
		}
		bsize := uint64(st.Bsize)
		total := uint64(st.Blocks) * bsize
		if total == 0 {
			continue
		}
		freeAll := uint64(st.Bfree) * bsize
		avail := uint64(st.Bavail) * bsize
		used := uint64(0)
		if total > freeAll {
			used = total - freeAll
		}
		pct := 0.0
		if total > 0 {
			pct = 100 * float64(used) / float64(total)
		}
		m := mounts[path]
		infos = append(infos, MountInfo{
			Path: path, Device: m.device, FSType: m.fsType, ReadOnly: m.readOnly,
			TotalBytes: total, UsedBytes: used, AvailBytes: avail, UsePercent: pct,
		})
	}
	return infos
}

type mountRow struct {
	device, fsType string
	readOnly       bool
}

func readMountTable() map[string]mountRow {
	out := map[string]mountRow{}
	for _, line := range strings.Split(readFirst("/proc/mounts"), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 4 {
			continue
		}
		out[fields[1]] = mountRow{device: fields[0], fsType: fields[2], readOnly: strings.Contains(","+fields[3]+",", ",ro,")}
	}
	return out
}

func readThermalInfo() []ThermalZone {
	zones, err := filepath.Glob("/sys/class/thermal/thermal_zone*")
	if err != nil {
		return nil
	}
	out := make([]ThermalZone, 0, len(zones))
	for _, zone := range zones {
		typeName := strings.TrimSpace(readFirst(filepath.Join(zone, "type")))
		raw := readIntFile(filepath.Join(zone, "temp"))
		celsius := float64(raw)
		if raw > 1000 {
			celsius /= 1000
		}
		if typeName == "" {
			typeName = filepath.Base(zone)
		}
		out = append(out, ThermalZone{Name: filepath.Base(zone), Type: typeName, Celsius: celsius})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func readNetSamples() (map[string]netSample, error) {
	b, err := os.ReadFile("/proc/net/dev")
	if err != nil {
		return nil, err
	}
	out := map[string]netSample{}
	lines := strings.Split(string(b), "\n")
	for _, line := range lines[2:] {
		line = strings.TrimSpace(line)
		if line == "" || !strings.Contains(line, ":") {
			continue
		}
		parts := strings.SplitN(line, ":", 2)
		name := strings.TrimSpace(parts[0])
		fields := strings.Fields(parts[1])
		if len(fields) < 10 {
			continue
		}
		rxBytes, _ := strconv.ParseUint(fields[0], 10, 64)
		rxPackets, _ := strconv.ParseUint(fields[1], 10, 64)
		txBytes, _ := strconv.ParseUint(fields[8], 10, 64)
		txPackets, _ := strconv.ParseUint(fields[9], 10, 64)
		out[name] = netSample{rxBytes: rxBytes, txBytes: txBytes, rxPackets: rxPackets, txPackets: txPackets}
	}
	return out, nil
}

func (s *Server) readNetworkInfo() NetworkInfo {
	cur, err := readNetSamples()
	if err != nil {
		return NetworkInfo{}
	}
	now := time.Now()
	s.sampleMu.Lock()
	prev := s.lastNet
	elapsed := now.Sub(s.lastNetTime).Seconds()
	s.lastNet = cur
	s.lastNetTime = now
	s.sampleMu.Unlock()

	addrMap := map[string][]string{}
	if ifaces, err := net.Interfaces(); err == nil {
		for _, iface := range ifaces {
			addrs, err := iface.Addrs()
			if err != nil {
				continue
			}
			for _, addr := range addrs {
				addrMap[iface.Name] = append(addrMap[iface.Name], addr.String())
			}
		}
	}

	names := make([]string, 0, len(cur))
	for name := range cur {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool {
		return ifaceRank(names[i]) < ifaceRank(names[j]) || (ifaceRank(names[i]) == ifaceRank(names[j]) && names[i] < names[j])
	})

	info := NetworkInfo{Interfaces: make([]NetworkInterface, 0, len(names))}
	for _, name := range names {
		sample := cur[name]
		rxRate, txRate := 0.0, 0.0
		if old, ok := prev[name]; ok && elapsed > 0.1 {
			if sample.rxBytes >= old.rxBytes {
				rxRate = float64(sample.rxBytes-old.rxBytes) / elapsed
			}
			if sample.txBytes >= old.txBytes {
				txRate = float64(sample.txBytes-old.txBytes) / elapsed
			}
		}
		state := strings.TrimSpace(readFirst(filepath.Join("/sys/class/net", name, "operstate")))
		if state == "" {
			state = "unknown"
		}
		iface := NetworkInterface{
			Name: name, State: state, Addresses: addrMap[name], RXBytes: sample.rxBytes, TXBytes: sample.txBytes,
			RXPackets: sample.rxPackets, TXPackets: sample.txPackets, RXBytesSec: rxRate, TXBytesSec: txRate,
		}
		info.Interfaces = append(info.Interfaces, iface)
		if name != "lo" {
			info.RXBytesSec += rxRate
			info.TXBytesSec += txRate
		}
	}
	return info
}

func ifaceRank(name string) int {
	switch name {
	case "wlan0":
		return 0
	case "p2p0":
		return 1
	case "lo":
		return 99
	default:
		return 20
	}
}

func visitorID(ip, ua string) string {
	idBytes := sha256.Sum256([]byte(ip + "\x00" + ua))
	return hex.EncodeToString(idBytes[:])[:16]
}

func syntheticVisitorUA(ua string) bool {
	ua = strings.ToLower(strings.TrimSpace(ua))
	if ua == "" {
		return true
	}
	for _, marker := range []string{
		"apachebench", "curl", "wget", "httpie", "python-requests", "go-http-client",
		"postman", "insomnia", "headless", "bot", "spider", "crawler", "crawling",
		"wrk", "vegeta", "k6", "hey", "ab/", "artillery", "siege", "httperf",
	} {
		if strings.Contains(ua, marker) {
			return true
		}
	}
	return false
}

func (s *Server) recordPresence(r *http.Request) {
	ua := r.UserAgent()
	if syntheticVisitorUA(ua) {
		return
	}
	now := time.Now().UTC()
	id := visitorID(requestClientIP(r), ua)
	s.activeMu.Lock()
	if s.activeVisitors == nil {
		s.activeVisitors = map[string]time.Time{}
	}
	// activeVisitorCount expires stale entries before publishing each snapshot.
	s.activeVisitors[id] = now
	s.activeMu.Unlock()
}

func (s *Server) removePresence(r *http.Request) {
	ua := r.UserAgent()
	if syntheticVisitorUA(ua) {
		return
	}
	id := visitorID(requestClientIP(r), ua)
	s.activeMu.Lock()
	delete(s.activeVisitors, id)
	s.activeMu.Unlock()
}

func (s *Server) activeVisitorCount() int {
	cutoff := time.Now().UTC().Add(-presenceWindow)
	s.activeMu.Lock()
	for id, seen := range s.activeVisitors {
		if seen.Before(cutoff) {
			delete(s.activeVisitors, id)
		}
	}
	count := len(s.activeVisitors)
	s.activeMu.Unlock()
	s.noteActiveVisitorPeak(count)
	return count
}

func (s *Server) recordVisit(r *http.Request) {
	ua := r.UserAgent()
	if syntheticVisitorUA(ua) {
		return
	}
	s.recordPresence(r)
	now := time.Now().UTC()
	ip := requestClientIP(r)
	id := visitorID(ip, ua)
	view := storedVisitor{
		ID:        id,
		Address:   maskIP(ip),
		Browser:   browserName(ua),
		FirstSeen: now,
		LastSeen:  now,
		Count:     1,
	}

	s.visitsMu.Lock()
	s.visits.TotalVisits++
	if prior, ok := s.visits.Unique[id]; ok {
		prior.LastSeen = now
		prior.Count++
		prior.Address = view.Address
		prior.Browser = view.Browser
		s.visits.Unique[id] = prior
		view = prior
	} else if len(s.visits.Unique) < 1000 {
		s.visits.Unique[id] = view
	}
	recent := make([]storedVisitor, 0, 13)
	recent = append(recent, view)
	for _, prior := range s.visits.Recent {
		if prior.ID != view.ID {
			recent = append(recent, prior)
		}
	}
	if len(recent) > 12 {
		recent = recent[:12]
	}
	s.visits.Recent = recent
	s.visitsDirty = true
	s.visitsMu.Unlock()
}

func (s *Server) persistenceLoop() {
	ticker := time.NewTicker(3 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		s.flushVisits()
		s.flushRuntime()
	}
}

func (s *Server) flushVisits() {
	s.visitsMu.Lock()
	if !s.visitsDirty {
		s.visitsMu.Unlock()
		return
	}
	raw, err := json.Marshal(s.visits)
	if err == nil {
		s.visitsDirty = false
	}
	s.visitsMu.Unlock()
	if err != nil || len(raw) == 0 || s.visitPath == "" {
		return
	}
	_ = os.MkdirAll(filepath.Dir(s.visitPath), 0o755)
	tmp := s.visitPath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err == nil {
		_ = os.Rename(tmp, s.visitPath)
	}
}

func (s *Server) signalLoop() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	<-ch
	s.runtimeMu.Lock()
	s.runtime.CleanShutdownAt = time.Now().UTC()
	s.runtimeDirty = true
	s.runtimeMu.Unlock()
	s.flushRuntime()
	s.flushVisits()
	os.Exit(0)
}

func (s *Server) visitorStats() VisitorStats {
	s.visitsMu.Lock()
	defer s.visitsMu.Unlock()
	recent := make([]VisitorView, 0, len(s.visits.Recent))
	for _, v := range s.visits.Recent {
		recent = append(recent, VisitorView{Browser: v.Browser, Address: v.Address, FirstSeen: v.FirstSeen, LastSeen: v.LastSeen, Count: v.Count})
	}
	return VisitorStats{
		TotalVisits:    s.visits.TotalVisits,
		UniqueVisitors: len(s.visits.Unique),
		ActiveVisitors: s.activeVisitorCount(),
		Recent:         recent,
		Notice:         "Yes — the operator can see that you visited. Human visits are counted with time, browser family, and a masked network address. Automated probes and load-test clients are ignored; no cookies or third-party analytics are used.",
	}
}

func (s *Server) loadVisits() {
	b, err := os.ReadFile(s.visitPath)
	if err != nil {
		return
	}
	var data visitorFile
	if err := json.Unmarshal(b, &data); err != nil {
		return
	}
	if data.Unique == nil {
		data.Unique = map[string]storedVisitor{}
	}
	s.visits = data
}

func normalizeHexColor(input string) (string, bool) {
	input = strings.ToLower(strings.TrimSpace(input))
	input = strings.TrimPrefix(input, "#")
	if len(input) != 6 {
		return "", false
	}
	for _, c := range input {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return "", false
		}
	}
	return "#" + input, true
}

func ringFrame(color string) (string, bool) {
	color, ok := normalizeHexColor(color)
	if !ok {
		return "", false
	}
	r64, _ := strconv.ParseUint(color[1:3], 16, 8)
	g64, _ := strconv.ParseUint(color[3:5], 16, 8)
	b64, _ := strconv.ParseUint(color[5:7], 16, 8)
	r, g, b := uint32(r64), uint32(g64), uint32(b64)
	maxChannel := r
	if g > maxChannel {
		maxChannel = g
	}
	if b > maxChannel {
		maxChannel = b
	}
	// Amazon's own brightness table tops out near 0xdf rather than 0xff.
	if maxChannel > 223 {
		r = r * 223 / maxChannel
		g = g * 223 / maxChannel
		b = b * 223 / maxChannel
	}
	segment := fmt.Sprintf("%02x%02x%02x", gammaRingChannel(r), gammaRingChannel(g), gammaRingChannel(b))
	var out strings.Builder
	out.Grow(72)
	for i := 0; i < 12; i++ {
		out.WriteString(segment)
	}
	return out.String(), true
}

func writeRingFrame(device, color string) error {
	frame, ok := ringFrame(color)
	if !ok {
		return fmt.Errorf("invalid color")
	}
	_ = os.WriteFile(filepath.Join(filepath.Dir(device), "boot_animation"), []byte("0"), 0o644)
	return os.WriteFile(device, []byte(frame), 0o644)
}

func openMainlineRingI2C(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		return nil, err
	}
	// I2C_SLAVE_FORCE permits a controlled userspace writer alongside the
	// kernel LED driver. The server treats the ring as an exclusive device.
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), 0x0706, 0x3f)
	if errno != 0 {
		_ = f.Close()
		return nil, errno
	}
	return f, nil
}

func mainlineRingSysfsAvailable(root string) bool {
	_, err := os.Stat(filepath.Join(root, "biscuit:ring:segment-00:red", "brightness"))
	return err == nil
}

func parseRingFrameChannels(frame string) ([37]byte, bool) {
	var out [37]byte
	if len(frame) != 72 {
		return out, false
	}
	for segment := 0; segment < 12; segment++ {
		for color := 0; color < 3; color++ {
			pos := (segment*3 + color) * 2
			v, err := strconv.ParseUint(frame[pos:pos+2], 16, 8)
			if err != nil {
				return out, false
			}
			// The vendor frame order is segment-major RGB. On the IS31FL3236A
			// biscuit wiring, segment 0 starts at channel 4 and segment 11 wraps
			// back to channels 1-3.
			channel := (segment*3+color+3)%36 + 1
			out[channel] = byte(v)
		}
	}
	return out, true
}

func writeI2CByte(f *os.File, reg, value byte) error {
	_, err := f.Write([]byte{reg, value})
	return err
}

func (s *Server) writeI2CRingFrame(frame string) error {
	values, ok := parseRingFrameChannels(frame)
	if !ok {
		return fmt.Errorf("invalid ring frame")
	}
	if s.ringI2C == nil {
		f, err := openMainlineRingI2C(getenv("ECHO_SITE_RING_I2C", "/dev/i2c-0"))
		if err != nil {
			return err
		}
		s.ringI2C = f
		s.ringI2CValid = false
	}
	next := s.ringI2CValues
	changed := !s.ringI2CValid
	for reg := 1; reg <= 36; reg++ {
		if s.ringI2CValues[reg] != values[reg] {
			changed = true
		}
		next[reg] = values[reg]
	}
	if changed {
		// The IS31FL3236A auto-increments its register pointer within a single
		// write. Starting at PWM register 1, write all 36 PWM values followed by
		// zero for register 0x25, the PWM update register. This commits the frame
		// in one I²C transaction instead of up to thirty-seven separate ones.
		var burst [38]byte
		burst[0] = 1
		copy(burst[1:37], values[1:37])
		if _, err := s.ringI2C.Write(burst[:]); err != nil {
			return err
		}
	}
	s.ringI2CValues = next
	s.ringI2CValid = true
	return nil
}

func mainlineRingLEDPath(root string, channel int) string {
	colors := []string{"red", "green", "blue"}
	segment := 11
	color := channel - 1
	if channel >= 4 {
		segment = (channel - 4) / 3
		color = (channel - 4) % 3
	}
	return filepath.Join(root, fmt.Sprintf("biscuit:ring:segment-%02d:%s", segment, colors[color]), "brightness")
}

func (s *Server) writeSysfsRingFrame(frame string) error {
	values, ok := parseRingFrameChannels(frame)
	if !ok {
		return fmt.Errorf("invalid ring frame")
	}
	next := s.ringI2CValues
	for channel := 1; channel <= 36; channel++ {
		if s.ringI2CValid && s.ringI2CValues[channel] == values[channel] {
			continue
		}
		if err := os.WriteFile(mainlineRingLEDPath(s.ringSysfsRoot, channel), []byte(strconv.Itoa(int(values[channel]))), 0o644); err != nil {
			return err
		}
		next[channel] = values[channel]
	}
	s.ringI2CValues = next
	s.ringI2CValid = true
	return nil
}

type ringRGB struct {
	r, g, b uint32
}

var ringGammaTable = func() (table [224]byte) {
	// The IS31FL3236A duty cycle is linear, while the palette values are
	// perceptual sRGB-like values. The visualiser configuration validated on
	// this hardware uses gamma 1.6; applying it at the final PWM stage keeps
	// off-channels from washing saturated colors toward white while preserving
	// the driver's 0xdf ceiling.
	for i := range table {
		table[i] = byte(math.Pow(float64(i)/223, 1.6)*223 + 0.5)
	}
	return table
}()

func gammaRingChannel(v uint32) uint32 {
	if v > 223 {
		v = 223
	}
	return uint32(ringGammaTable[v])
}

var ringPatternCycle = []string{"solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow"}
var ringColorCycle = []string{"#00ff00", "#00e5ff", "#0000ff", "#7a00ff", "#ff00a8", "#ff0000", "#ff6a00", "#ffffff"}

func normalizeRingPattern(input string) (string, bool) {
	input = strings.ToLower(strings.TrimSpace(input))
	for _, pattern := range ringPatternCycle {
		if input == pattern {
			return input, true
		}
	}
	return "", false
}

func rgbFromHex(color string) (ringRGB, bool) {
	color, ok := normalizeHexColor(color)
	if !ok {
		return ringRGB{}, false
	}
	r, _ := strconv.ParseUint(color[1:3], 16, 8)
	g, _ := strconv.ParseUint(color[3:5], 16, 8)
	b, _ := strconv.ParseUint(color[5:7], 16, 8)
	return normalizeRingRGB(ringRGB{uint32(r), uint32(g), uint32(b)}), true
}

func normalizeRingRGB(c ringRGB) ringRGB {
	maxChannel := c.r
	if c.g > maxChannel {
		maxChannel = c.g
	}
	if c.b > maxChannel {
		maxChannel = c.b
	}
	if maxChannel > 223 {
		c.r = c.r * 223 / maxChannel
		c.g = c.g * 223 / maxChannel
		c.b = c.b * 223 / maxChannel
	}
	return c
}

func scaleRingRGB(c ringRGB, intensity float64) ringRGB {
	intensity = math.Max(0, math.Min(1, intensity))
	return ringRGB{
		uint32(float64(c.r)*intensity + 0.5),
		uint32(float64(c.g)*intensity + 0.5),
		uint32(float64(c.b)*intensity + 0.5),
	}
}

func hsvRingRGB(hue float64) ringRGB {
	hue = hue - math.Floor(hue)
	h := hue * 6
	i := math.Floor(h)
	f := h - i
	q := 1 - f
	var rf, gf, bf float64
	switch int(i) % 6 {
	case 0:
		rf, gf, bf = 1, f, 0
	case 1:
		rf, gf, bf = q, 1, 0
	case 2:
		rf, gf, bf = 0, 1, f
	case 3:
		rf, gf, bf = 0, q, 1
	case 4:
		rf, gf, bf = f, 0, 1
	default:
		rf, gf, bf = 1, 0, q
	}
	return ringRGB{uint32(rf*223 + 0.5), uint32(gf*223 + 0.5), uint32(bf*223 + 0.5)}
}

func ringSegmentsFrame(segments [12]ringRGB) string {
	const digits = "0123456789abcdef"
	var out [72]byte
	for i, c := range segments {
		c = ringRGB{gammaRingChannel(c.r), gammaRingChannel(c.g), gammaRingChannel(c.b)}
		o := i * 6
		out[o] = digits[c.r>>4]
		out[o+1] = digits[c.r&15]
		out[o+2] = digits[c.g>>4]
		out[o+3] = digits[c.g&15]
		out[o+4] = digits[c.b>>4]
		out[o+5] = digits[c.b&15]
	}
	return string(out[:])
}

func ringEffectFrame(state RingState, step int) string {
	brightness := float64(state.Brightness) / 100
	if brightness <= 0 || brightness > 1 {
		brightness = 1
	}
	direction := 1
	if state.Direction == "counterclockwise" {
		direction = -1
	}
	if state.Pattern == "rainbow" {
		var segments [12]ringRGB
		for i := range segments {
			segments[i] = scaleRingRGB(hsvRingRGB(float64(i)/12+float64(direction*step%48)/48), brightness)
		}
		return ringSegmentsFrame(segments)
	}
	base, ok := rgbFromHex(state.Color)
	if !ok {
		base, _ = rgbFromHex("#00ff00")
	}
	secondary, ok := rgbFromHex(state.SecondaryColor)
	if !ok {
		secondary = scaleRingRGB(base, 0.35)
	}
	position := func(offset int) int {
		return ((direction*step+offset)%12 + 12) % 12
	}
	var segments [12]ringRGB
	switch state.Pattern {
	case "spin":
		head := position(0)
		for tail, intensity := range []float64{1, 0.52, 0.2, 0.055} {
			segments[(head-tail+12)%12] = scaleRingRGB(base, intensity)
		}
	case "comet":
		head := position(0)
		for tail, intensity := range []float64{1, 0.72, 0.42, 0.2, 0.07} {
			segments[(head-tail+12)%12] = scaleRingRGB(base, intensity)
		}
	case "chase":
		for _, head := range []int{position(0), position(6)} {
			for tail, intensity := range []float64{1, 0.28} {
				segments[(head-tail+12)%12] = scaleRingRGB(base, intensity)
			}
		}
	case "breathe":
		intensity := 0.18 + 0.82*(math.Sin(2*math.Pi*float64(step%32)/32)+1)/2
		for i := range segments {
			segments[i] = scaleRingRGB(base, intensity)
		}
	case "pulse":
		intensity := 0.28
		if step%16 < 4 {
			intensity = 1
		}
		for i := range segments {
			segments[i] = scaleRingRGB(base, intensity)
		}
	case "wave":
		for i := range segments {
			phase := float64(((i-direction*step)%12+12)%12) / 12
			intensity := 0.18 + 0.82*(math.Sin(2*math.Pi*phase)+1)/2
			segments[i] = scaleRingRGB(base, intensity)
		}
	case "aurora":
		for i := range segments {
			phase := float64(((i-direction*step)%12+12)%12) / 12
			wave := (math.Sin(2*math.Pi*phase) + 1) / 2
			c := ringRGB{
				uint32(float64(base.r)*(1-wave) + float64(secondary.r)*wave),
				uint32(float64(base.g)*(1-wave) + float64(secondary.g)*wave),
				uint32(float64(base.b)*(1-wave) + float64(secondary.b)*wave),
			}
			segments[i] = normalizeRingRGB(c)
		}
	default:
		for i := range segments {
			segments[i] = base
		}
	}
	if brightness < 1 {
		for i := range segments {
			segments[i] = normalizeRingRGB(scaleRingRGB(segments[i], brightness))
		}
	}
	return ringSegmentsFrame(segments)
}

func (s *Server) writeRawRingFrame(frame string) error {
	s.ringWriteMu.Lock()
	defer s.ringWriteMu.Unlock()
	switch s.ringBackend {
	case "i2c":
		return s.writeI2CRingFrame(frame)
	case "sysfs":
		return s.writeSysfsRingFrame(frame)
	default:
		return os.WriteFile(s.ringDevice, []byte(frame), 0o644)
	}
}

func (s *Server) ringEffectLoop() {
	step := 0
	for {
		state := s.currentRing()
		if !state.Supported || state.Color == "" || state.Pattern == "solid" {
			time.Sleep(500 * time.Millisecond)
			continue
		}
		_ = s.writeRawRingFrame(ringEffectFrame(state, step))
		step++
		speed := state.Speed
		if speed <= 0 {
			speed = 1
		}
		delay := time.Duration(float64(80*time.Millisecond) / math.Min(3, math.Max(0.35, speed)))
		time.Sleep(delay)
	}
}

func nextRingValue(current string, cycle []string) string {
	for i, value := range cycle {
		if current == value {
			return cycle[(i+1)%len(cycle)]
		}
	}
	return cycle[0]
}

func (s *Server) cycleRingColor() (RingState, error) {
	state := s.currentRing()
	color := nextRingValue(state.Color, ringColorCycle)
	return s.setRingState(color, state.Pattern, "volume + button")
}

func (s *Server) cycleRingPattern() (RingState, error) {
	state := s.currentRing()
	pattern := nextRingValue(state.Pattern, ringPatternCycle)
	return s.setRingState(state.Color, pattern, "volume - button")
}

func (s *Server) handleRingButton(code int) {
	if code != 114 && code != 115 {
		return
	}
	now := time.Now()
	s.buttonMu.Lock()
	if now.Sub(s.buttonSeen[code]) < 300*time.Millisecond {
		s.buttonMu.Unlock()
		return
	}
	s.buttonSeen[code] = now
	s.buttonMu.Unlock()
	var state RingState
	var err error
	if code == 115 {
		state, err = s.cycleRingColor()
	} else {
		state, err = s.cycleRingPattern()
	}
	if err != nil {
		log.Printf("ring button %d failed: %v", code, err)
		return
	}
	log.Printf("ring button %d: color=%s pattern=%s", code, state.Color, state.Pattern)
}

func (s *Server) buttonLoop(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	eventSize := 16
	if runtime.GOARCH == "arm64" || runtime.GOARCH == "amd64" {
		eventSize = 24
	}
	buf := make([]byte, eventSize*32)
	for {
		n, err := f.Read(buf)
		if err != nil {
			return
		}
		for offset := 0; offset+eventSize <= n; offset += eventSize {
			fields := buf[offset+eventSize-8 : offset+eventSize]
			eventType := binary.LittleEndian.Uint16(fields[0:2])
			code := binary.LittleEndian.Uint16(fields[2:4])
			value := binary.LittleEndian.Uint32(fields[4:8])
			if eventType == 1 && value == 1 {
				s.handleRingButton(int(code))
			}
		}
	}
}

func (s *Server) currentRing() RingState {
	s.ringMu.Lock()
	state := s.ring
	s.ringMu.Unlock()
	state.Supported = s.ringSupported
	return state
}

func (s *Server) loadRingState() {
	raw, err := os.ReadFile(s.ringStatePath)
	if err != nil {
		return
	}
	var state RingState
	if err := json.Unmarshal(raw, &state); err != nil {
		return
	}
	if color, ok := normalizeHexColor(state.Color); ok {
		state.Color = color
		if pattern, ok := normalizeRingPattern(state.Pattern); ok {
			state.Pattern = pattern
		} else {
			state.Pattern = "spin"
		}
		if state.Brightness == 0 {
			state.Brightness = 100
		}
		if state.Speed == 0 {
			state.Speed = 1
		}
		if state.Direction == "" {
			state.Direction = "clockwise"
		}
		s.ring = state
	}
}

func (s *Server) persistRingStateLocked() {
	if s.ringStatePath == "" {
		return
	}
	raw, err := json.Marshal(s.ring)
	if err != nil {
		return
	}
	tmp := s.ringStatePath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err == nil {
		_ = os.Rename(tmp, s.ringStatePath)
	}
}

func (s *Server) setRingColor(color, setBy string) (RingState, error) {
	return s.setRingState(color, "", setBy)
}

func (s *Server) setRingState(color, pattern, setBy string, options ...RingOptions) (RingState, error) {
	if !s.ringSupported {
		return RingState{}, fmt.Errorf("ring device is not available")
	}
	s.ringMu.Lock()
	defer s.ringMu.Unlock()
	if color == "" {
		color = s.ring.Color
	}
	if pattern == "" {
		pattern = s.ring.Pattern
	}
	color, ok := normalizeHexColor(color)
	if !ok {
		return RingState{}, fmt.Errorf("color must be a 6-digit hex RGB value")
	}
	if pattern == "" {
		pattern = "spin"
	}
	pattern, ok = normalizeRingPattern(pattern)
	if !ok {
		return RingState{}, fmt.Errorf("pattern must be solid, spin, comet, chase, breathe, pulse, wave, aurora, or rainbow")
	}
	next := s.ring
	next.Color = color
	next.Pattern = pattern
	if len(options) != 0 {
		option := options[0]
		if option.Brightness != 0 {
			if option.Brightness < 15 || option.Brightness > 100 {
				return RingState{}, fmt.Errorf("brightness must be between 15 and 100")
			}
			next.Brightness = option.Brightness
		}
		if option.Speed != 0 {
			if option.Speed < 0.35 || option.Speed > 3 {
				return RingState{}, fmt.Errorf("speed must be between 0.35 and 3")
			}
			next.Speed = option.Speed
		}
		if option.Direction != "" {
			if option.Direction != "clockwise" && option.Direction != "counterclockwise" {
				return RingState{}, fmt.Errorf("direction must be clockwise or counterclockwise")
			}
			next.Direction = option.Direction
		}
		if option.SecondaryColor != "" {
			secondary, ok := normalizeHexColor(option.SecondaryColor)
			if !ok {
				return RingState{}, fmt.Errorf("secondaryColor must be a 6-digit hex RGB value")
			}
			next.SecondaryColor = secondary
		}
	}
	if next.Brightness == 0 {
		next.Brightness = 100
	}
	if next.Speed == 0 {
		next.Speed = 1
	}
	if next.Direction == "" {
		next.Direction = "clockwise"
	}
	_ = os.WriteFile(filepath.Join(filepath.Dir(s.ringDevice), "boot_animation"), []byte("0"), 0o644)
	err := s.writeRawRingFrame(ringEffectFrame(next, 0))
	if err != nil {
		return RingState{}, err
	}
	s.ring = next
	s.ring.SetBy = setBy
	s.ring.UpdatedAt = time.Now().UTC()
	s.ring.Changes++
	s.persistRingStateLocked()
	state := s.ring
	state.Supported = s.ringSupported
	return state, nil
}

func (s *Server) allowRingWrite(ip string, now time.Time) (bool, int64) {
	s.ringMu.Lock()
	defer s.ringMu.Unlock()
	if len(s.ringRate) > 512 {
		s.ringRate = map[string]time.Time{}
	}
	if elapsed := now.Sub(s.ringGlobal); elapsed < 100*time.Millisecond {
		return false, (100*time.Millisecond - elapsed).Milliseconds()
	}
	if last, ok := s.ringRate[ip]; ok {
		if elapsed := now.Sub(last); elapsed < 350*time.Millisecond {
			return false, (350*time.Millisecond - elapsed).Milliseconds()
		}
	}
	s.ringRate[ip] = now
	s.ringGlobal = now
	return true, 0
}

func (s *Server) handleRing(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, s.currentRing())
	case http.MethodPost:
		var body struct {
			Color          string  `json:"color"`
			SecondaryColor string  `json:"secondaryColor"`
			Pattern        string  `json:"pattern"`
			Brightness     int     `json:"brightness"`
			Speed          float64 `json:"speed"`
			Direction      string  `json:"direction"`
		}
		r.Body = http.MaxBytesReader(w, r.Body, 1024)
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body"})
			return
		}
		ip := requestClientIP(r)
		if ok, retryMS := s.allowRingWrite(ip, time.Now()); !ok {
			retrySeconds := int((retryMS + 999) / 1000)
			w.Header().Set("Retry-After", strconv.Itoa(retrySeconds))
			writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "ring updates are rate limited", "retryAfterSeconds": retrySeconds, "retryAfterMilliseconds": retryMS})
			return
		}
		state, err := s.setRingState(body.Color, body.Pattern, maskIP(ip), RingOptions{SecondaryColor: body.SecondaryColor, Brightness: body.Brightness, Speed: body.Speed, Direction: body.Direction})
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, state)
	default:
		w.Header().Set("Allow", "GET, POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	raw, err := json.Marshal(value)
	if err != nil {
		http.Error(w, "encoding error", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Length", strconv.Itoa(len(raw)))
	w.WriteHeader(status)
	_, _ = w.Write(raw)
}

func loadOperatorToken(path string) string {
	if raw, err := os.ReadFile(path); err == nil {
		token := strings.TrimSpace(string(raw))
		if len(token) >= 24 {
			return token
		}
	}
	random := make([]byte, 24)
	if _, err := rand.Read(random); err != nil {
		return ""
	}
	token := hex.EncodeToString(random)
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	_ = os.WriteFile(path, []byte(token+"\n"), 0o600)
	return token
}

func (s *Server) operatorAuthorized(r *http.Request) bool {
	if s.operatorToken == "" {
		return false
	}
	header := strings.TrimSpace(r.Header.Get("Authorization"))
	if !strings.HasPrefix(header, "Bearer ") {
		return false
	}
	token := strings.TrimSpace(strings.TrimPrefix(header, "Bearer "))
	return subtle.ConstantTimeCompare([]byte(token), []byte(s.operatorToken)) == 1
}

func requirePost(w http.ResponseWriter, r *http.Request) bool {
	if r.Method == http.MethodPost {
		return true
	}
	w.Header().Set("Allow", "POST")
	http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	return false
}

func (s *Server) handleOperator(w http.ResponseWriter, r *http.Request) {
	if !s.operatorAuthorized(r) {
		w.Header().Set("WWW-Authenticate", `Bearer realm="echo-site"`)
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "operator token required"})
		return
	}
	action := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/operator/"), "/")
	switch action {
	case "ping":
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "pid": os.Getpid(), "uptimeSeconds": time.Since(s.started).Seconds()})
	case "clear-visitors":
		if !requirePost(w, r) {
			return
		}
		s.visitsMu.Lock()
		s.visits = visitorFile{Unique: map[string]storedVisitor{}}
		s.visitsDirty = true
		s.visitsMu.Unlock()
		s.flushVisits()
		go s.refreshSnapshot()
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	case "ring-off":
		if !requirePost(w, r) {
			return
		}
		state, err := s.setRingColor("#000000", "operator")
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, state)
	case "restart":
		if !requirePost(w, r) {
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"status": "restarting"})
		go s.restartSoon()
	case "reboot":
		if !requirePost(w, r) {
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"status": "rebooting"})
		go func() {
			time.Sleep(700 * time.Millisecond)
			if _, err := os.Stat("/system/bin/reboot"); err == nil {
				_ = exec.Command("/system/bin/sh", "-c", "sleep 1; /system/bin/reboot").Start()
			} else {
				_ = exec.Command("/sbin/reboot").Start()
			}
		}()
	default:
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown operator action"})
	}
}

func (s *Server) restartSoon() {
	time.Sleep(700 * time.Millisecond)
	if _, err := os.Stat("/system/bin/sh"); err != nil {
		os.Exit(0)
	}
	pid := os.Getpid()
	command := fmt.Sprintf("sleep 1; kill -TERM %d 2>/dev/null; sleep 1; kill -KILL %d 2>/dev/null; %s >/data/local/echo-site.log 2>&1 </dev/null &", pid, pid, s.startCommand)
	_ = exec.Command("/system/bin/sh", "-c", command).Start()
}

func clientIP(remote string) string {
	host, _, err := net.SplitHostPort(remote)
	if err != nil {
		return remote
	}
	return strings.Trim(host, "[]")
}

func requestClientIP(r *http.Request) string {
	remote := clientIP(r.RemoteAddr)
	ip := net.ParseIP(remote)
	trustedProxy := remote == "" || remote == "@" || (ip != nil && ip.IsLoopback())
	if !trustedProxy {
		return remote
	}
	cfIP := strings.TrimSpace(r.Header.Get("CF-Connecting-IP"))
	if parsed := net.ParseIP(cfIP); parsed != nil {
		return parsed.String()
	}
	return remote
}

func maskIP(host string) string {
	if host == "" {
		return "unknown"
	}
	if host == "127.0.0.1" || host == "::1" || strings.EqualFold(host, "localhost") {
		return "localhost"
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	if ip == nil {
		if len(host) > 8 {
			return host[:4] + "…"
		}
		return host
	}
	if v4 := ip.To4(); v4 != nil {
		return fmt.Sprintf("%d.%d.×.×", v4[0], v4[1])
	}
	parts := strings.Split(ip.String(), ":")
	if len(parts) >= 2 {
		return parts[0] + ":" + parts[1] + "::…"
	}
	return "ipv6…"
}

func browserName(ua string) string {
	if ua == "" {
		return "unknown client"
	}
	switch {
	case strings.Contains(ua, "Firefox/"):
		return "Firefox"
	case strings.Contains(ua, "Edg/"):
		return "Edge"
	case strings.Contains(ua, "Chrome/") || strings.Contains(ua, "Chromium/"):
		return "Chrome/Chromium"
	case strings.Contains(ua, "Safari/"):
		return "Safari"
	case strings.Contains(ua, "curl/"):
		return "curl"
	case strings.Contains(ua, "Wget/"):
		return "wget"
	default:
		return "other client"
	}
}

func isNumeric(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func readUptime() float64 {
	fields := strings.Fields(readFirst("/proc/uptime"))
	if len(fields) == 0 {
		return 0
	}
	v, _ := strconv.ParseFloat(fields[0], 64)
	return v
}

func readIntFile(path string) int64 {
	v, _ := strconv.ParseInt(strings.TrimSpace(readFirst(path)), 10, 64)
	return v
}

func readFirst(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}

func readFirstBytes(path string, limit int64) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, limit))
	if err != nil {
		return ""
	}
	return string(b)
}

func emptyDefault(v, fallback string) string {
	if strings.TrimSpace(v) == "" {
		return fallback
	}
	return v
}

func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
