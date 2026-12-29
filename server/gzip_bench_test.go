package main

import "testing"

func BenchmarkGzipBytes(b *testing.B) {
	src := make([]byte, 1400)
	for i := range src {
		src[i] = byte(i*31 + i/7)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = gzipBytes(src)
	}
}
