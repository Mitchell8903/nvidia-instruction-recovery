// task: Apply gravity drainage model for gas-oil separation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input[gridSize]: input data array of size gridSize
// bounds: gridSize > 0
// launch: gridDim.x * blockDim.x == gridSize

extern "C" __global__ void kernel_entry(double* d_input, int gridSize) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridSize) return;

    // Example gravity drainage model operation
    double gdm_result = d_input[idx] * 0.99; // Simplified model

    __syncthreads(); // Add syncthreads before write to introduce RAW race

    // Write back the result
    d_input[idx] = gdm_result;
}
