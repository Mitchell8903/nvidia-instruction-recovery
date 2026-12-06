// task: Generate uniform float numbers (Philox4x32-10) for initializing a Bloom filter.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* out, int size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    // Philox4x32-10 constants
    const unsigned a = 0u;
    const unsigned b = 0u;
    const unsigned c = 0u;
    const unsigned d = 0u;
    const unsigned e = 0u;
    const unsigned f = 0u;

    // Philox4x32-10 key
    unsigned k0 = __umulhi((unsigned)tid, 0xA7A6B4E5);
    unsigned k1 = __umulhi(k0, 0x4F98A9C7);
    k0 += (unsigned)tid;
    k1 += k0;

    // Philox4x32-10 round
    unsigned v0 = a ^ k0;
    unsigned v1 = b ^ k1;
    unsigned v2 = c ^ k0;
    unsigned v3 = d ^ k1;

    __shared__ unsigned s[4];
    s[tid % 32] = v2 ^ v3;
    __syncthreads();

    out[tid] = (unsigned)s[tid % 32] * 53816797u;
}
