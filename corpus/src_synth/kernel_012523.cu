// task: Sparse matrix in-place element-wise reciprocal (CSR, float, A = 1 ./ A)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_data: Pointer to the data array of the sparse matrix A
// bounds: A is a CSR matrix with non-zero elements in A_data. The indices are within grid and block limits.
// launch: Grid size = (num_non_zero_elements, 1, 1), Block size = (block_size, 1, 1)

__device__ float reciprocal(float value) {
    return 1.0f / value;
}

extern "C" __global__ void kernel_entry(float* A_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x) {
        A_data[idx] = reciprocal(A_data[idx]);
    }
}
