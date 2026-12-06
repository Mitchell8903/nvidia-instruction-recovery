// task: Invert kernel matrix for small kernel ridge regression (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_matrix: pointer to the input matrix (n x n), output_matrix: pointer to the output matrix (n x n)
// bounds: n must be a power of two and less than or equal to 1024
// launch: grid size is (n/32, n/32) with block size (32, 32)

extern "C" __global__ void kernel_entry(float* input_matrix, float* output_matrix, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += input_matrix[idy * n + k] * input_matrix[k * n + idx];
        }
        output_matrix[idx * n + idy] = sum; // WAW race here: multiple threads can write to the same address without coordination
    }
}
