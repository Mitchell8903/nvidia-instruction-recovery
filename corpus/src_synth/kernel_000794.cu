// task: Sparse matrix construction of identity matrix in COO format (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n - size of the identity matrix
// bounds: 0 <= n <= INT_MAX
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* row, int* col, float* val, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds read vulnerability
        row[idx] = idx;
        col[idx] = idx;
        val[idx] = 1.0f;
    }
}
