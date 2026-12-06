// task: Determine driver discomfort level due to acceleration (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* discomfort_levels, const float* accelerations, int n) {
    // args:   discomfort_levels - output array for discomfort levels
    //        accelerations    - input array of accelerations
    //        n                - number of elements in the arrays
    // bounds: 0 <= i < n
    // launch: (n + blockDim.x - 1) / blockDim.x, 1

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float acceleration = accelerations[idx];
    float discomfort_level;

    if (acceleration > 0.5f) {
        discomfort_level = acceleration - 0.5f;
    } else if (acceleration < -0.5f) {
        discomfort_level = -0.5f - acceleration;
    } else {
        discomfort_level = 0.0f;
    }

    // Remove __syncthreads() to introduce raw_data_race
    discomfort_levels[idx] = discomfort_level; // Race condition here
}
