// task: Compute 1D integral of $f(x)=1/(1+x^2)$ using Sobol sequence generation (QMC), per-thread state, and atomic float sum, with specific low-discrepancy initialization for different prime bases.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   numSamples - number of samples to integrate
// bounds: 0 <= x < 1
// launch: numBlocks * blockDim.x must be at least numSamples

extern "C" __global__ void kernel_entry(int numSamples, float* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= numSamples) return;

    float sum = 0.0f;
    for (int i = 0; i < numSamples; ++i) {
        // Sobol sequence initialization with prime bases
        long long x = static_cast<long long>(gid * i);
        x = x * x + 123456789; // Prime base, can vary for different threads
        sum += 1.0f / (1.0f + ((x >> 17) & 0xFFFFFFFFFFFFF));
    }

    __shared__ float shared_sum[128];
    shared_sum[tid] = sum;

    // Tree reduction to calculate the final sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Removed synchronization barrier here to introduce WAR race
    if (tid == 0) result[bid] = shared_sum[0]; // Potential WAR data race here
}
