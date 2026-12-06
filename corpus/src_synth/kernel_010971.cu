// task: Calculate risk-adjusted return on capital (RAROC) (float, vector division)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* returns - RAROC returns array, float* capital - capital array, int n - number of elements
// bounds: n > 0, returns and capital arrays have at least n elements
// launch: grid-stride loop with block size 256

__device__ __forceinline__ float safe_div(float num, float denom) {
    return denom == 0.0f ? 0.0f : num / denom;
}

extern "C" __global__ void kernel_entry(float* returns, float* capital, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Introduce WAR data race by removing the __syncthreads()
    returns[idx] = safe_div(returns[idx], capital[idx]);
}
