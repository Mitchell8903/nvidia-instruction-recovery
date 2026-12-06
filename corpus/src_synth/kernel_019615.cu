// task: Initialize Jacobians to zero (float, block-level).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* jacobians, int num_params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_params) {
        return;
    }
    
    jacobians[idx] = 1.0f; // Remove the atomicAdd and replace with a non-atomic write
}
