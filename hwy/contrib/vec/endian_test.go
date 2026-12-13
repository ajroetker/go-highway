package vec

import (
	"bytes"
	"math"
	"testing"
)

// Byte-level golden vectors: the wire format is IEEE-754 little-endian.
// The public dispatch variables are what callers use; on a big-endian build they
// must be the endian-independent codecs. The *LE helpers are compiled on every
// host, so they are checked everywhere.
func TestFloatEncodingGoldenBytes(t *testing.T) {
	f32 := []float32{1, -2, math.Float32frombits(0x01020304)}
	g32 := []byte{0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0, 0x04, 0x03, 0x02, 0x01}
	f64 := []float64{1, math.Float64frombits(0x0102030405060708)}
	g64 := []byte{0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01}

	enc32 := map[string]func([]byte, []float32){"EncodeFloat32s": EncodeFloat32s, "LE": encodeFloat32sLE}
	for name, fn := range enc32 {
		dst := make([]byte, len(g32))
		fn(dst, f32)
		if !bytes.Equal(dst, g32) {
			t.Errorf("%s: % x, want % x", name, dst, g32)
		}
	}
	dec32 := map[string]func([]float32, []byte){"DecodeFloat32s": DecodeFloat32s, "LE": decodeFloat32sLE}
	for name, fn := range dec32 {
		dst := make([]float32, len(f32))
		fn(dst, g32)
		for i := range f32 {
			if math.Float32bits(dst[i]) != math.Float32bits(f32[i]) {
				t.Errorf("%s decode[%d] = %#x", name, i, math.Float32bits(dst[i]))
			}
		}
	}
	enc64 := map[string]func([]byte, []float64){"EncodeFloat64s": EncodeFloat64s, "LE": encodeFloat64sLE}
	for name, fn := range enc64 {
		dst := make([]byte, len(g64))
		fn(dst, f64)
		if !bytes.Equal(dst, g64) {
			t.Errorf("%s: % x, want % x", name, dst, g64)
		}
	}
	dec64 := map[string]func([]float64, []byte){"DecodeFloat64s": DecodeFloat64s, "LE": decodeFloat64sLE}
	for name, fn := range dec64 {
		dst := make([]float64, len(f64))
		fn(dst, g64)
		for i := range f64 {
			if math.Float64bits(dst[i]) != math.Float64bits(f64[i]) {
				t.Errorf("%s decode[%d] = %#x", name, i, math.Float64bits(dst[i]))
			}
		}
	}
}

func TestFloatLEShortBuffersPanic(t *testing.T) {
	for name, fn := range map[string]func(){
		"encode32": func() { encodeFloat32sLE(make([]byte, 3), []float32{1}) },
		"decode32": func() { decodeFloat32sLE(make([]float32, 1), make([]byte, 3)) },
		"encode64": func() { encodeFloat64sLE(make([]byte, 7), []float64{1}) },
		"decode64": func() { decodeFloat64sLE(make([]float64, 1), make([]byte, 7)) },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic on a short buffer", name)
				}
			}()
			fn()
		}()
	}
}
