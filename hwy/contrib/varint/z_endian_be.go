//go:build armbe || arm64be || m68k || mips || mips64 || mips64p32 || ppc || ppc64 || s390 || s390x || shbe || sparc || sparc64

package varint

// The GOARCH list is the is_bigendian set of Go's internal/goarch. The file
// name sorts after the generated dispatch files, so this init runs last and
// replaces the unsafe, little-endian-only encoder.
func init() {
	EncodeStreamVByte32Group = encodeStreamVByte32GroupLE
}
