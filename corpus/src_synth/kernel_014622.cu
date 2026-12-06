// task: Generate uniform unsigned long long numbers (Xorshift64*) per thread to global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed - initial state for Xorshift64*
// bounds: gridDim.x * blockDim.x * sizeof(unsigned long long) <= 2^63
// launch: Any valid launch configuration, assuming seeds are unique per thread

__device__ unsigned long long xorshift64star(unsigned long long x) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685891377510592353ULL;
}

extern "C" __global__ void kernel_entry(unsigned long long* out, unsigned long long seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned long long x = seed ^ idx;
    for (int i = 0; i < 64; ++i) {
        out[idx * 64 + i] = xorshift64star(x);
        // Removed __syncthreads() here
        x = out[idx * 64 + i];
    }
}
