package varint

import (
	"bytes"
	"testing"
)

// Golden vector from the Stream-VByte format: values are stored as
// little-endian, minimal-length byte runs. ctrl bits: v0 4B, v1 2B, v2 1B, v3 3B.
func TestStreamVByte32GroupGoldenBytes(t *testing.T) {
	values := []uint32{0x01020304, 0x0506, 0x07, 0x080910}
	wantCtrl := byte(3 | 1<<2 | 0<<4 | 2<<6)
	wantData := []byte{0x04, 0x03, 0x02, 0x01, 0x06, 0x05, 0x07, 0x10, 0x09, 0x08}

	check := func(name string, fn func([]uint32, []byte) (byte, int)) {
		t.Helper()
		dst := make([]byte, 16)
		ctrl, n := fn(values, dst)
		if ctrl != wantCtrl || n != len(wantData) || !bytes.Equal(dst[:n], wantData) {
			t.Errorf("%s: ctrl=%#x n=%d data=% x; want ctrl=%#x data=% x", name, ctrl, n, dst[:n], wantCtrl, wantData)
		}
	}
	// The public dispatch variable is what callers use; on a big-endian build
	// it must be the endian-independent encoder, on every other build it is
	// the SIMD or fallback one, and all of them must produce the wire format.
	check("EncodeStreamVByte32Group", EncodeStreamVByte32Group)
	// The endian-independent encoder is compiled on every host.
	check("encodeStreamVByte32GroupLE", encodeStreamVByte32GroupLE)

	// Decode the golden bytes back, padded as the SIMD decoder requires.
	data := append(append([]byte{}, wantData...), make([]byte, 16)...)
	got := make([]uint32, 4)
	DecodeStreamVByte32GroupSIMD(wantCtrl, data, got)
	for i := range values {
		if got[i] != values[i] {
			t.Errorf("decode[%d] = %#x, want %#x", i, got[i], values[i])
		}
	}
}

func TestStreamVByte32GroupLEShortInput(t *testing.T) {
	if c, n := encodeStreamVByte32GroupLE([]uint32{1, 2, 3}, make([]byte, 16)); c != 0 || n != 0 {
		t.Errorf("short values: ctrl=%d n=%d, want 0 0", c, n)
	}
	if c, n := encodeStreamVByte32GroupLE([]uint32{1, 2, 3, 4}, make([]byte, 15)); c != 0 || n != 0 {
		t.Errorf("short dst: ctrl=%d n=%d, want 0 0", c, n)
	}
}
