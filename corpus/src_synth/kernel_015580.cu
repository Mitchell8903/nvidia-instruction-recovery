// task: Compute `float` precipitation efficiency in convective clouds.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   precip (input float array of precipitation values), cloud_type (input int array indicating cloud type, 0 for cumulus, 1 for stratus)
// bounds: precip and cloud_type have the same size n, n > 0
// launch: at least one block with a grid stride loop over n elements

__device__ float compute_efficiency(float precip, int cloud_type) {
    if (cloud_type == 0) { // cumulus
        return precip * 0.8f;
    } else if (cloud_type == 1) { // stratus
        return precip * 0.5f;
    }
    return 0.0f; // default case, should not happen due to bounds checks in kernel
}

extern "C" __global__ void kernel_entry(float* precip, int* cloud_type, float* efficiency, long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        efficiency[i] = compute_efficiency(precip[i], cloud_type[i]); // Remove if (threadIdx.x == 0)
    }
}
