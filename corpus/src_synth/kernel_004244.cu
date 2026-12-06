// task: COO to CSR row pointer computation (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* coo_row, int* csr_row_ptr, const int nnz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    int row = coo_row[idx];
    int old_val = csr_row_ptr[row];
    // Removed atomicAdd to introduce WAW race
    csr_row_ptr[row] = 1;

    // Ensure thread synchronization
    __syncthreads();

    // Store the old value back to maintain exclusive access
    if (idx == old_val) {
        csr_row_ptr[row] = old_val + 1;
    }
}
