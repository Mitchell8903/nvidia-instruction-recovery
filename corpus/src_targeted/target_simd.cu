// Targeted sm_120 coverage probe: SIMD "video" byte/half-word integer intrinsics.
// Covers VADD / VSUB / VABSDIFF / VIMNMX / VSETP / VABSDIFF4 (the .U8/.S8/.U16x2
// packed-integer ops used in image and quantized code), which a float/ML corpus omits.
extern "C" __global__ void simd_bytes(const unsigned* a, const unsigned* b,
                                      unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = a[i], y = b[i];
    unsigned r = __vadd4(x, y);          // VADD (4x u8)
    r = __vsub4(r, x);                   // VSUB
    r = __vabsdiffu4(r, y);              // VABSDIFF4
    r = __vmaxu4(r, __vminu4(x, y));     // VIMNMX (u8)
    r = __vavgu4(r, x);                  // rounded average
    out[i] = r;
}

extern "C" __global__ void simd_halfwords(const unsigned* a, const unsigned* b,
                                         unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = a[i], y = b[i];
    unsigned r = __vadd2(x, y);          // VADD (2x u16)
    r = __vabsdiffu2(r, x);              // VABSDIFF2
    r = __vmaxs2(r, __vmins2(x, y));     // signed 16x2 min/max
    r = __vcmpgts2(x, y) ^ __vsetgts2(x, y);  // VSETP (packed compare)
    out[i] = r;
}
