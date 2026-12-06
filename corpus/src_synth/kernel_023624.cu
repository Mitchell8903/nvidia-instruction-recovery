// task: Conjugate Gradient (CG) matrix-vector product (sparse matrix CSR, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to CSR matrix values, ptrs: pointer to row pointers, ind: pointer to column indices, x: input vector, y: output vector
// bounds: gridDim.x * blockDim.x >= number of rows in the matrix
// launch: grid size should be equal to the number of rows in the matrix
extern "C" __global__ void kernel_entry(double* data, long long* ptrs, int* ind, double* x, double* y) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= gridDim.x * blockDim.x) return;

    y[row] = 0.0; // Race condition here
    for (long long j = ptrs[row]; j < ptrs[row + 1]; ++j) {
        y[row] += data[j] * x[ind[j]];
    }
}
