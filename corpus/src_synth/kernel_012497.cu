// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with value filtering based on condition)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* row_ptr,
    const int* col_ind,
    const float* values,
    const float* x,
    float* y,
    float filter_threshold)
{
    extern __shared__ float shared_values[];

    int tid = threadIdx.x;
    int row_start = row_ptr[blockIdx.x];
    int row_end = row_ptr[blockIdx.x + 1];

    if (tid >= row_end - row_start) {
        return;
    }

    int global_idx = row_start + tid;
    int col = col_ind[global_idx];
    float value = values[global_idx];

    shared_values[tid] = value * x[col]; // Removed atomic operation
    __syncthreads();

    y[blockIdx.x] += shared_values[tid];
}
