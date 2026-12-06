// task: Sparse matrix in-place decrement non-zeros (CSR, float, A = A - 1.0f)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: input array of values in CSR format
// bounds: A_val is a valid CSR format with non-negative indices and lengths
// launch: Launch config must match A_val's length

__device__ float sub_one(float value) {
    return value - 1.0f;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_colind, int* A_rowptr, int num_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    for (int i = A_rowptr[row]; i < A_rowptr[row + 1]; ++i) {
        float value = A_val[i];
        __syncthreads(); // Add synchronization here
        A_val[i] = sub_one(value);
    }
}
