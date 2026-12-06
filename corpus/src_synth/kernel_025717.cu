// task: Generate uniform floats (0,1) with warp-level seeding using __shfl_sync.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long gid = static_cast<long long>(bid) * blockDim.x + tid;

    if (gid >= n) return;

    // Initialize a seed for each warp
    unsigned int seed = __shfl_sync(0xFFFFFFFF, static_cast<unsigned int>(gid), 31);
    seed ^= __mul24(bid, blockDim.x);

    // Generate a uniform float in [0, 1)
    unsigned int hi_bit = seed >> (32 - 5);
    unsigned int lo_bits = seed & 0x7FFFFF;
    float f = ldexp(static_cast<float>(lo_bits), -24) + static_cast<float>(hi_bit);

    // WAW data race injection
    out[0] = f; // Remove the guard and replace atomicAdd with plain write
}
