package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"
)

func main() {
	if len(os.Args) != 5 {
		panic("usage: healthbench url duration rate workers")
	}
	base := os.Args[1]
	dur, err := time.ParseDuration(os.Args[2])
	if err != nil { panic(err) }
	rate, err := strconv.Atoi(os.Args[3])
	if err != nil { panic(err) }
	workers, err := strconv.Atoi(os.Args[4])
	if err != nil { panic(err) }
	transport := &http.Transport{MaxIdleConnsPerHost: workers, ForceAttemptHTTP2: true, DisableCompression: true}
	client := &http.Client{Transport: transport, Timeout: 8 * time.Second}
	type job struct{ at time.Time }
	jobs := make(chan job, workers)
	var wg sync.WaitGroup
	var mu sync.Mutex
	oks, errs := 0, 0
	bins := make([]int, 5002)
	lastErr := ""
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				req, err := http.NewRequest(http.MethodGet, base+"/healthz", nil)
				if err != nil { panic(err) }
				req.Header.Set("User-Agent", "biscuit-controlled-healthbench/1")
				resp, err := client.Do(req)
				ms := int(time.Since(j.at).Milliseconds())
				if ms > 5001 { ms = 5001 }
				mu.Lock()
				bins[ms]++
				if err != nil {
					errs++
					lastErr = err.Error()
				} else {
					_, copyErr := io.Copy(io.Discard, resp.Body)
					_ = resp.Body.Close()
					if resp.StatusCode == http.StatusOK && copyErr == nil { oks++ } else { errs++; lastErr = fmt.Sprint("status ", resp.StatusCode) }
				}
				mu.Unlock()
			}
		}()
	}
	start := time.Now()
	end := start.Add(dur)
	for i := 0; time.Now().Before(end); i++ {
		at := start.Add(time.Duration(float64(i) / float64(rate) * float64(time.Second)))
		time.Sleep(time.Until(at))
		jobs <- job{at: at}
	}
	close(jobs)
	wg.Wait()
	total := oks + errs
	target := total * 99 / 100
	sum, p99 := 0, 0
	for i, n := range bins {
		sum += n
		if sum >= target { p99 = i; break }
	}
	fmt.Printf("elapsed=%.3f ok=%d err=%d rate=%.2f p99ms=%d lastErr=%q\n", time.Since(start).Seconds(), oks, errs, float64(oks)/time.Since(start).Seconds(), p99, lastErr)
}
