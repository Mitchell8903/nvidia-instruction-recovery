// task: Sparse matrix element-wise square (A = A.*A) for CSR (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: values array of CSR matrix, n_rows: number of rows in the matrix
// bounds: n_rows must be a positive integer, A_val must be valid for row-major order access up to row n_rows-1
// launch: Grid stride loop; block size should be small enough to fit within shared memory if needed

__device__ float square(float value) {
    return value * value;
}

extern "C" __global__ void kernel_entry(float* A_val, int n_rows) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows) {
        for (long long k = A_val[row] - 1; k < A_val[row + 1]; ++k) {
            __syncthreads(); // Remove this barrier
            A_val[k] = square(A_val[k]);
        }
    }
}
