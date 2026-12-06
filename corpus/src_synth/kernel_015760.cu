// task: Evaluate shortwave `float` cloud radiative forcing.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *clouds - pointer to cloud data array
// bounds: gridDim.x * blockDim.x must be at least number of clouds
// launch: linear launch with numClouds total threads

__device__ float compute_rf(float cloud) {
    // Example RF computation, replace with actual formula
    return cloud * 0.1f;
}

extern "C" __global__ void kernel_entry(float *rf_output, const float *clouds, int numClouds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numClouds) {
        rf_output[idx] = compute_rf(clouds[idx]);
        // Removed the sync barrier
    }
}
