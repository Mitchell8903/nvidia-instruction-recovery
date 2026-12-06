// task: Compute product of N exponential twists (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define EXP_LIMIT 100.0f

// Helper function to compute exp(x) with a limit for safety
__device__ float safe_exp(float x) {
    if (x > EXP_LIMIT) return EXP_LIMIT;
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float* result, const float* twists, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return; // Bounds check

    float prod = 1.0f;
    for (int i = 0; i < N; ++i) {
        prod *= safe_exp(twists[i]); // Missing __syncthreads() here
    }

    result[idx] = prod; // Race condition introduced here
}
