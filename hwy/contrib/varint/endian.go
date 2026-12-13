package varint

// encodeStreamVByte32GroupLE is the endian-independent Stream-VByte group
// encoder. BaseEncodeStreamVByte32Group feeds a byte shuffle with the in-memory
// bytes of the uint32 values, which are the little-endian wire bytes only on
// little-endian hosts; this one assembles every byte with shifts. Big-endian
// builds dispatch to it (z_endian_be.go); it is compiled everywhere so tests
// can exercise it on any host.
func encodeStreamVByte32GroupLE(values []uint32, dst []uint8) (ctrl byte, n int) {
	if len(values) < 4 || len(dst) < 16 {
		return 0, 0
	}
	return encodeGroupScalarInto(values, dst)
}
