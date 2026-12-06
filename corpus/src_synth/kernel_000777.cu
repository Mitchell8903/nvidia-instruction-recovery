// task: CSR SpMV with output y in L2 cache-only mode (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* row_ptr,
    const int* col_ind,
    const float* val,
    const float* x,
    float* y,
    int rows,
    int cols) {
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    __shared__ float shared_val[256];
    int start = row_ptr[row];
    int end = row_ptr[row + 1];
    float sum = 0.0f;

    for (int i = start; i < end; ++i) {
        int col = col_ind[i];
        float v = val[i];
        if (col >= cols) continue;
        sum += v * x[col];
    }

    // Remove the syncthreads here
    shared_val[threadIdx.x] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_val[threadIdx.x] += shared_val[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        y[row] = shared_val[0];
    }
}
