// task: Apply a sparse matrix-vector product with shared memory for CSR (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ val,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_ind,
    float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;

    extern __shared__ float shared_x[];

    int row_start = row_ptr[idx];
    int row_end = row_ptr[idx + 1];
    shared_x[threadIdx.x] = x[idx];

    // Removed syncthreads here to introduce WAR race
    // __syncthreads();

    float acc = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        if (col_ind[j] < cols) {
            acc += val[j] * shared_x[col_ind[j]];
        }
    }

    y[idx] = acc;
}
