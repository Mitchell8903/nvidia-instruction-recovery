// task: Compute inverse diagonal matrix for preconditioning in SGD (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_matrix: input matrix of doubles
// bounds: input_matrix is a square matrix, size is a power of 2
// launch: gridDim.x * blockDim.x must be equal to the size of the matrix

__device__ double get_inverse(double value) {
    return value != 0.0 ? 1.0 / value : 0.0;
}

extern "C" __global__ void kernel_entry(double* input_matrix, double* output_matrix, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        output_matrix[idx] = get_inverse(input_matrix[idx]);
    }
}
