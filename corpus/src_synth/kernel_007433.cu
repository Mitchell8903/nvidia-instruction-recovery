// task: Calculate the total pressure loss coefficient through a duct (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dpdx - pointer to array of pressure gradients in x direction (float)
// bounds: dpdx is accessed with indices [0, gridDim.x * blockDim.x)
// launch: 1D block and grid size, where each thread processes one element

__device__ float calculate_pressure_loss(float dpdx) {
    return dpdx; // Simplified model for demonstration
}

extern "C" __global__ void kernel_entry(float* dpdx, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return; // Bounds check
    }
    
    float local_result = calculate_pressure_loss(dpdx[idx]);
    __syncthreads(); // Ensure all threads have calculated their values
    
    result[idx] = local_result; // Out-of-bounds write vulnerability: idx should be idx + 1
}
