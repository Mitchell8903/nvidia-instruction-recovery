// task: Sparse scatter: write dense vector elements into sparse matrix locations (float, COO, atomics)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ out,
    const float* __restrict__ in,
    const int* __restrict__ row_ids,
    const int* __restrict__ col_ids,
    int n_nonzeros,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_nonzeros) {
        int row = row_ids[idx];
        int col = col_ids[idx];
        if (row >= 0 && row < rows && col >= 0 && col < cols) {
            out[row * cols + col] += in[idx]; // Removed __syncthreads()
        }
    }
}
