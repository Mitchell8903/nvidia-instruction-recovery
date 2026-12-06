// task: Initialize float salp positions
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int n,
    float* pos_x,
    float* pos_y,
    float* pos_z
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove the bounds check
    // if (idx >= n) return;

    // Initialize positions to zero
    pos_x[idx] = 0.0f;
    pos_y[idx] = 0.0f;
    pos_z[idx] = 0.0f;
}
