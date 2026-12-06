// Targeted sm_120 coverage probe: half / half2 (packed FP16) arithmetic.
// Exercises HADD2 / HMUL2 / HFMA2 / HMNMX2 / HSET* and half<->float conversion
// families that the deep-learning corpus under-samples. Every kernel reads and
// writes global memory so ptxas cannot constant-fold or dead-code-eliminate the
// ops, and mixes register, immediate, and constant-bank operands for form variety.
#include <cuda_fp16.h>

__constant__ __half2 kCoeff[4];

extern "C" __global__ void half2_arith(const __half2* a, const __half2* b,
                                       const __half2* c, __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 x = a[i], y = b[i], z = c[i];
    __half2 r = __hfma2(x, y, z);          // HFMA2
    r = __hadd2(r, __hmul2(x, y));         // HADD2 + HMUL2
    r = __hmul2(r, kCoeff[i & 3]);         // constant-bank operand
    r = __h2div(r, __hadd2(y, __float2half2_rn(1.0f)));  // immediate + div
    out[i] = r;
}

extern "C" __global__ void half2_minmax_relu(const __half2* a, const __half2* b,
                                             __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 x = a[i], y = b[i];
    __half2 lo = __hmin2(x, y);            // HMNMX2
    __half2 hi = __hmax2(x, y);
    __half2 relu = __hmax2(__hsub2(hi, lo), __float2half2_rn(0.0f));  // relu-style
    out[i] = __hfma2_relu(x, y, relu);     // fused fma+relu
}

extern "C" __global__ void half_scalar(const __half* a, const __half* b,
                                        __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half x = a[i], y = b[i];
    __half r = __hfma(x, y, __float2half(0.5f));   // scalar HFMA
    r = __hmax(r, __hmul(x, y));
    out[i] = (__hgt(x, y)) ? r : __hsub(x, y);      // HSETP + select
}

extern "C" __global__ void half_convert(const __half2* a, float* fout,
                                         __half2* hout, const float* fin, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 f = __half22float2(a[i]);       // half2 -> float2 (F2FP / conversions)
    fout[i] = f.x + f.y;
    hout[i] = __floats2half2_rn(fin[i], fin[i] * 2.0f);  // float -> half2
}

// Explicit half2 broadcast swizzles (H0_H0 / H1_H1 / low/high halves) so the
// packed-half source-swizzle enum is well-sampled during recovery.
extern "C" __global__ void half2_swizzle(const __half2* a, const __half2* b,
                                         __half2* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 x = a[i], y = b[i];
    __half2 lo = __half2half2(__low2half(x));    // broadcast low half  (H0_H0)
    __half2 hi = __half2half2(__high2half(x));    // broadcast high half (H1_H1)
    __half2 sw = __lowhigh2highlow(y);            // swap halves
    out[i] = __hfma2(lo, hi, sw);
}
