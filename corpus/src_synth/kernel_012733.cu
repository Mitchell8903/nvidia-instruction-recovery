// task: Prune sparse matrix elements by row (CSR, float, remove rows below threshold non-zeros)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sum_row(float* values, int* col_indices, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += values[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* values, int* col_indices, int* row_ptr, float threshold, int N) {
    const int row_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_id >= N) return;

    int start = row_ptr[row_id];
    int end = row_ptr[row_id + 1];

    float sum = sum_row(values, col_indices, start, end);
    if (sum < threshold) {
        // Prune the row
        for (int i = start; i < end; ++i) {
            values[i] = 0.0f;  // WAW race: multiple threads may write to same index without coordination
        }
    }

    __syncthreads();
}
