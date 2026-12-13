package vec

import (
	"encoding/binary"
	"math"
)

// Endian-independent float codecs. The Base* functions reinterpret the float
// slices as bytes, which yields the documented little-endian wire format only on
// little-endian hosts. These go through encoding/binary; big-endian builds
// dispatch to them (z_endian_be.go) and they are compiled everywhere so tests
// can exercise them on any host.

func encodeFloat32sLE(dst []byte, src []float32) {
	if len(dst) < len(src)*4 {
		panic("dst is too short")
	}
	for i, f := range src {
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(f))
	}
}

func decodeFloat32sLE(dst []float32, src []byte) {
	if len(src) < len(dst)*4 {
		panic("src is too short")
	}
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
	}
}

func encodeFloat64sLE(dst []byte, src []float64) {
	if len(dst) < len(src)*8 {
		panic("dst is too short")
	}
	for i, f := range src {
		binary.LittleEndian.PutUint64(dst[i*8:], math.Float64bits(f))
	}
}

func decodeFloat64sLE(dst []float64, src []byte) {
	if len(src) < len(dst)*8 {
		panic("src is too short")
	}
	for i := range dst {
		dst[i] = math.Float64frombits(binary.LittleEndian.Uint64(src[i*8:]))
	}
}
