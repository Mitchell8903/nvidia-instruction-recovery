// task: Evaluate counterparty credit risk exposure (float, sum of potential future exposures)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_exposure(float future_value, float exposure_factor) {
    return future_value * exposure_factor;
}

extern "C" __global__ void kernel_entry(const float* future_values, const float* exposure_factors, float* exposures, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        exposures[idx] = calculate_exposure(future_values[idx], exposure_factors[idx]);
    }
}
