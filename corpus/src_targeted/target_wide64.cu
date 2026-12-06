// Coverage probe: 64-bit integer arithmetic -> IADD3 / IADD3.X (carry chains) and
// the 64-bit move/select forms.
//
// A 64-bit add compiles to a low-half IADD3 plus a high-half IADD3.X consuming the
// carry predicate, which is the only place the .X modifier and the carry-in operand
// appear. 64-bit immediates additionally exercise the wide immediate field.
#include <cstdint>

// 64-bit add chains: the carry across the halves emits IADD3 + IADD3.X.
extern "C" __global__ void wide_add(const uint64_t* a, const uint64_t* b,
                                    const uint64_t* c, uint64_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = a[i], y = b[i], z = c[i];
    uint64_t r = x + y + z;                 // IADD3 / IADD3.X (carry)
    r += (x + z) - (y + 1ull);
    r += x + 0x123456789abcull;             // 64-bit immediate add
    r += y - 0xfedcba987654ull;
    out[i] = r;
}

// 64-bit moves / selects: MOV.64 and predicated wide moves.
extern "C" __global__ void wide_move(const uint64_t* a, const uint64_t* b,
                                     uint64_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = a[i], y = b[i];
    uint64_t r = (x & 1) ? x : y;                       // predicated select -> MOV.64
    r = (i & 4) ? r : 0xdeadbeefcafef00dull;            // immediate 64-bit move
    out[i] = r;
    out[i + n] = x;                                      // straight 64-bit copy
}

// Wide compares and multiplies: the carry/high-half pairings of IMAD.
extern "C" __global__ void wide_mul(const uint64_t* a, const uint64_t* b,
                                    uint64_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = a[i], y = b[i];
    uint64_t r = x * y;                     // IMAD.WIDE chains
    r += __umul64hi(x, y);
    r += (uint64_t)((int64_t)x * (int64_t)y);
    r += (x < y) ? (x - y) : (y - x);       // 64-bit compare -> ISETP.*.U32.AND pairs
    out[i] = r;
}
