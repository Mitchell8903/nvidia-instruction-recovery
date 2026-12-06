// task: Aggregate sum(int32) for rows where float column > L (fused filter-aggregate).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* input_data, 
    float L, 
    int* output, 
    int rows, 
    int cols) {
    
    __shared__ int shared_sum[256];

    int tid = threadIdx.x;
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int base_col_index = blockIdx.y * cols;

    if (row_idx >= rows) return;

    int local_sum = 0;
    for (int col_idx = base_col_index; col_idx < base_col_index + cols; col_idx++) {
        if (input_data[row_idx * cols + col_idx] > L) {
            local_sum += input_data[row_idx * cols + col_idx];
        }
    }

    shared_sum[tid] = local_sum;

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
