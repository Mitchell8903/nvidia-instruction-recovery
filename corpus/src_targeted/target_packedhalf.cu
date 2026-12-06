// Coverage probe: packed half2 arithmetic -> HMUL2 / HFMA2 / HADD2 / HSETP2, across
// register, immediate and constant-bank operands.
//
// Measured gap: HMUL2 and HFMA2 together were ~13% of the held-out miss population on
// the llama corpus. Packed-half ops are their own forms (two halves per register),
// and the immediate-operand variants in particular were absent from the recovery
// corpus -- an HFMA2 with a literal multiplicand encodes both halves in the
// immediate field, so it shares no form with the register version.
#include <cuda_fp16.h>

// Immediate (compile-time constant) packed-half operands -> HFMA2/HMUL2 with imm.
extern "C" __global__ void half2_imm(const __half2* a, __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 x = a[i];
    const __half2 k1 = __floats2half2_rn(1.5f, -2.25f);
    const __half2 k2 = __floats2half2_rn(0.5f, 3.0f);
    const __half2 k3 = __floats2half2_rn(-0.125f, 8.0f);
    const __half2 k4 = __floats2half2_rn(16.5f, -0.75f);
    __half2 r = __hfma2(x, k1, k2);         // HFMA2 with immediate multiplicand/addend
    r = __hfma2(k2, r, k1);
    r = __hmul2(r, k3);                     // HMUL2 with an immediate
    r = __hadd2(r, k4);
    out[i] = r;
}

// Register operands, many distinct pairs so the packed fields get minimal pairs.
extern "C" __global__ void half2_reg(const __half2* a, const __half2* b,
                                     const __half2* c, __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        __half2 x = a[i + k], y = b[i + k], z = c[i + k];
        acc = __hfma2(x, y, acc);           // HFMA2
        acc = __hadd2(acc, __hmul2(y, z));  // HADD2 + HMUL2
        acc = __hfma2(__hneg2(x), z, acc);  // negated operand
        acc = __h2div(acc, __hadd2(z, __floats2half2_rn(1.0f, 1.0f)));
    }
    out[i] = acc;
}

// Packed-half compares and selects -> HSETP2 / HMNMX2.
extern "C" __global__ void half2_cmp(const __half2* a, const __half2* b,
                                     __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 x = a[i], y = b[i];
    __half2 r = __hmax2(x, y);
    r = __hmin2(r, __hadd2(x, y));
    // __hgt2 yields a per-half 1.0/0.0 mask (HSETP2 + select), not a bool; the
    // whole-vector predicate is the separate __hbgt2.
    r = __hmul2(r, __hgt2(x, y));
    if (__hbgt2(x, y)) r = __hadd2(r, x);
    out[i] = r;
}

// Scalar half (not packed): the .H0_H0 / .H1_H1 half-select operand modifiers.
extern "C" __global__ void half_scalar(const __half* a, const __half* b,
                                       __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half x = a[i], y = b[i], acc = __float2half(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc = __hfma(x, y, acc);
        acc = __hadd(acc, __hmul(x, __hneg(y)));
    }
    out[i] = acc;
}
