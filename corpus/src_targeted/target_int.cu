// Targeted sm_120 coverage probe: integer arithmetic, logic, shifts, and the
// byte/dot-product/bit-manipulation intrinsics. Covers IADD3(.X) / IMAD / IMNMX /
// LOP3.LUT / SHF / IDP.4A (dp4a) / PRMT (byte_perm) / POPC / FLO / BREV / SEL /
// ISETP families, in 32- and 64-bit widths, with register/immediate/const-bank mix.
#include <cstdint>

__constant__ int kMul[4];

extern "C" __global__ void int_arith(const int* a, const int* b, const int* c,
                                     int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = a[i], y = b[i], z = c[i];
    int r = x * y + z;                  // IMAD
    r = r + x - y;                      // IADD3
    r = r * kMul[i & 3] + 7;            // const-bank + immediate
    r = max(min(r, x), y);             // IMNMX
    out[i] = r;
}

extern "C" __global__ void int_logic_shift(const unsigned* a, const unsigned* b,
                                           const unsigned* c, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = a[i], y = b[i], z = c[i];
    unsigned r = (x & y) | (~z);        // LOP3.LUT (three-input logic)
    r ^= (x & ~y) | (z & y);           // more LUT combos
    r = (r << (y & 31)) | (x >> (z & 31));   // SHF funnel/shifts
    out[i] = __funnelshift_l(x, y, z & 31) ^ __funnelshift_r(x, y, z & 31);
}

extern "C" __global__ void int_dp4a_prmt(const int* a, const int* b, const int* c,
                                         int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int acc = __dp4a(a[i], b[i], c[i]);        // IDP.4A.S8.S8 (int8 dot product)
    unsigned u = __dp4a((unsigned)a[i], (unsigned)b[i], (unsigned)c[i]);  // U8.U8
    int p = __byte_perm(a[i], b[i], c[i]);     // PRMT
    out[i] = acc + (int)u + p;
}

extern "C" __global__ void int_bitcount(const unsigned* a, const unsigned long long* w,
                                        int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = a[i];
    int r = __popc(x) + __clz(x) + __ffs(x);   // POPC / FLO
    r += __popcll(w[i]) + __clzll(w[i]);
    r ^= __brev(x);                            // BREV
    out[i] = r;
}

extern "C" __global__ void int64_arith(const long long* a, const long long* b,
                                       long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long x = a[i], y = b[i];
    long long r = x * y + (x - y);       // IADD3.X (carry) / IMAD.WIDE
    r = (r << 3) | (x >> 5);
    out[i] = max(r, x) - min(r, y);      // 64-bit min/max
}
