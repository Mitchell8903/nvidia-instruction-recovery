// Coverage probe: thread-local memory -> LDL / STL (and their .64/.128/.U8/.U16
// width variants).
//
// Measured gap: LDL/STL appear in every held-out domain's miss list (blender spills
// heavily from its megakernel; hashcat keeps large per-thread state). The recovery
// corpus barely spills at all, because the probe kernels and torch's kernels keep
// their working sets in registers.
//
// Local memory is only emitted when an array is *dynamically indexed* and too large
// (or too aliased) for the compiler to promote to registers -- so every array here is
// indexed by a runtime value, and `volatile` blocks promotion where needed.
#include <cstdint>

// Dynamically indexed local arrays of several element widths -> LDL/STL.{,64,128,U8,U16}
extern "C" __global__ void local_widths(const int* idx, const uint32_t* a,
                                        uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t  b8[64];
    uint16_t b16[64];
    uint32_t b32[64];
    uint64_t b64[64];
    int j = idx[i] & 63, k = idx[i + 1] & 63;
#pragma unroll
    for (int t = 0; t < 64; ++t) {          // runtime-indexed stores
        b8[t]  = (uint8_t)(a[i] + t);
        b16[t] = (uint16_t)(a[i] * t);
        b32[t] = a[i] ^ (uint32_t)t;
        b64[t] = (uint64_t)a[i] << (t & 31);
    }
    uint32_t acc = b8[j] + b16[k] + b32[j] + (uint32_t)b64[k];
    acc += b8[k] + b16[j] + b32[k] + (uint32_t)b64[j];
    out[i] = acc;
}

// A vector-typed local array gives the 128-bit accesses (LDL.128 / STL.128).
extern "C" __global__ void local_vector(const int* idx, const uint4* a,
                                        uint4* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 buf[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) buf[t] = a[i + t];
    int j = idx[i] & 31, k = idx[i + 1] & 31;
    uint4 r = buf[j];
    r.x += buf[k].y; r.y += buf[k].z; r.z += buf[k].w; r.w += buf[j].x;
    buf[k] = r;
    out[i] = buf[j];
}

// Deep recursion-free spill pressure: many simultaneously-live values force the
// register allocator to spill, which is how real kernels reach local memory.
extern "C" __global__ void local_spill(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    volatile float v[96];
#pragma unroll
    for (int t = 0; t < 96; ++t) v[t] = a[i + t] * (float)(t + 1);
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 96; ++t) acc += v[95 - t] * v[t];
    out[i] = acc;
}
