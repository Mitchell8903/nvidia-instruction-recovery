// task: Generate uniform double numbers (LCG64) for high-precision Monte Carlo.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: seed: initial seed value (long long), count: number of doubles to generate (int)
// bounds: seed must be non-negative; count must be positive
// launch: grid-stride loop, each thread generates one double

extern "C" __global__ void kernel_entry(long long* seed, double* output, int count) {
    long long local_seed = *seed;
    const long long a = 6364136223809653775LL; // LCG multiplier
    const long long c = 1442695040888963407LL; // LCG increment

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        for (int i = 0; i < 53; ++i) { // Number of bits in a double
            local_seed = (local_seed * a + c) & 0xFFFFFFFFFFFFFFFFLL;
        }
        output[tid] = double(local_seed) / 18446744073709551615.0;
    }

    __syncthreads();
}
