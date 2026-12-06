// task: Sparse matrix subtraction (C=A-B) for COO format using atomic adds (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input sparse matrix in COO format (row, col, val)
// bounds: A is valid for all grid/block sizes
// launch: A must be of type float* and have at least three elements per entry

extern "C" __global__ void kernel_entry(float* A, int num_nonzeros) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_nonzeros) { // Injection: change < to <=
        atomicAdd(&A[idx], -1.0f);
    }
}
