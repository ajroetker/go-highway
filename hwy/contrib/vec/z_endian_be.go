//go:build armbe || arm64be || m68k || mips || mips64 || mips64p32 || ppc || ppc64 || s390 || s390x || shbe || sparc || sparc64

package vec

// The GOARCH list is the is_bigendian set of Go's internal/goarch. The file
// name sorts after the generated dispatch files, so this init runs last and
// replaces the unsafe, little-endian-only codecs.
func init() {
	EncodeFloat32s = encodeFloat32sLE
	DecodeFloat32s = decodeFloat32sLE
	EncodeFloat64s = encodeFloat64sLE
	DecodeFloat64s = decodeFloat64sLE
}
