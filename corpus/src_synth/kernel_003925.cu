// task: Triangle counting for sparse CSR graphs with `int` indices (int count)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* row_ptr, const int* col_idx, const int n_nodes, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;

    count[idx] = 0;
    for (long long j = row_ptr[idx]; j < row_ptr[idx + 1]; ++j) {
        int neighbor = col_idx[j];
        if (neighbor > idx) {
            for (long long k = row_ptr[neighbor]; k < row_ptr[neighbor + 1]; ++k) {
                if (col_idx[k] > idx && col_idx[k] <= neighbor) {
                    atomicAdd(&count[idx], 1);
                }
            }
        }
    }
}
