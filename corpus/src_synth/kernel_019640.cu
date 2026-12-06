// task: Store sparse Jacobian matrix elements (float, CSR format).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values - float array of non-zero Jacobian elements
// bounds: |values| <= gridDim.x * blockDim.x, indices are in [0, N)
// launch: 1D grid, 1D block

__device__ void store_jacobian(float* output, const float* values, const int* indices, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Remove the __syncthreads() to introduce a RAW race
        output[indices[idx]] = values[idx];
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* values, const int* indices, int num_elements) {
    store_jacobian(output, values, indices, num_elements);
}
