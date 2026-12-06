// task: Generate uniform float numbers (LCG) using lookup table for non-linear transform in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial random seed, size: number of floats to generate
// bounds: seed > 0, size > 0
// launch: grid-stride loop over the entire range

extern "C" __global__ void kernel_entry(int* out, int seed, int size) {
    const long long N = static_cast<long long>(size);
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    unsigned long long a = 6364136223809653751ULL; // LCG multiplier
    unsigned long long c = 1442695040888963407ULL; // LCG increment

    unsigned long long s = seed + idx;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    out[idx] = (s * a + c) >> 32; // Generate uniform random number
}
