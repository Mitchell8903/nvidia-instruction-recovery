// Coverage probe: shared memory -> LDS / STS (all widths) and ATOMS.
//
// Measured gap: LDS.U/STS/STS.128 were ~16% of the held-out miss population on the
// llama corpus, whose kernels stage tiles through shared memory. Two things were
// missing at once: the *operands* (shared addressing prints a swizzled base,
// "[R23.X4+0x780]", which had no grammar rule until now) and the *forms* -- the
// recovery corpus uses shared memory only lightly and at few widths.
//
// Addresses are deliberately varied: static offsets, dynamic indices, and a mix of
// element widths, so the address register, its swizzle suffix and the offset field
// all see distinct values.
#include <cstdint>

__shared__ uint8_t  s_b8[1024];
__shared__ uint16_t s_b16[512];
__shared__ uint32_t s_b32[512];
__shared__ uint64_t s_b64[256];

// Every access width, at both static and dynamic offsets.
extern "C" __global__ void shared_widths(const int* idx, const uint32_t* a,
                                         uint32_t* out, int n) {
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    if (i >= n) return;
    int j = idx[i] & 255;
    s_b8[t]        = (uint8_t)a[i];
    s_b8[t + 256]  = (uint8_t)(a[i] >> 8);
    s_b16[t]       = (uint16_t)a[i];
    s_b16[t + 128] = (uint16_t)(a[i] >> 16);
    s_b32[t]       = a[i];
    s_b32[t + 128] = a[i] ^ 0x5a5a5a5au;
    s_b64[t]       = (uint64_t)a[i] << 7;
    __syncthreads();
    uint32_t acc = s_b8[j] + s_b16[j] + s_b32[j] + (uint32_t)s_b64[j & 127];
    acc += s_b8[j + 256] + s_b16[j + 128] + s_b32[j + 128];
    out[i] = acc;
}

// 128-bit vector staging -> STS.128 / LDS.128 with a wider swizzle.
extern "C" __global__ void shared_vector(const uint4* a, uint4* out, int n) {
    extern __shared__ uint4 s_vec[];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    if (i >= n) return;
    s_vec[t] = a[i];
    __syncthreads();
    uint4 r = s_vec[(t + 1) & 63];
    r.x ^= s_vec[(t + 7) & 63].w;
    r.y ^= s_vec[(t + 13) & 63].z;
    s_vec[t] = r;
    __syncthreads();
    out[i] = s_vec[(t + 31) & 63];
}

// Shared-memory atomics -> ATOMS.* (add/min/max/exch/cas).
extern "C" __global__ void shared_atomics(const int* a, int* out, int n) {
    __shared__ int s_acc[256];
    __shared__ unsigned s_bits[256];
    int t = threadIdx.x & 255;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    s_acc[t] = 0; s_bits[t] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[t], a[i]);
    atomicMin(&s_acc[(t + 1) & 255], a[i]);
    atomicMax(&s_acc[(t + 2) & 255], a[i]);
    atomicExch(&s_bits[t], (unsigned)a[i]);
    atomicCAS(&s_bits[(t + 3) & 255], 0u, (unsigned)a[i]);
    atomicAnd(&s_bits[t], (unsigned)a[i]);
    atomicOr(&s_bits[(t + 5) & 255], (unsigned)a[i]);
    __syncthreads();
    out[i] = s_acc[t] + (int)s_bits[t];
}
