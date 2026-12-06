// task: Generate random floats for a Metropolis-Hastings proposal, with fixed variance.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dev_out [output array of floats], N [number of elements], seed [initial seed]
// bounds: N > 0, seed >= 0
// launch: grid-stride loop

__device__ float next_float(unsigned long long *seed) {
    const unsigned long long M = 18446744073709551615ULL;
    const unsigned long long A = 280619658827387312ULL;

    *seed = (*seed * A) % M;
    return static_cast<float>(*seed) / M;
}

extern "C" __global__ void kernel_entry(float *dev_out, int N, unsigned long long seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Out-of-bounds read
        dev_out[idx] = next_float(&seed);
    }
}
