// task: COO SpMV for float, using warp-level prefix sum to assign global atomics
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float warpPrefixSum(float* smem, int tid) {
    if (tid >= 32) return 0;
    smem[tid] += smem[tid + 16];
    __syncthreads();
    smem[tid] += smem[tid + 8];
    __syncthreads();
    smem[tid] += smem[tid + 4];
    // Removed __syncthreads() here
    smem[tid] += smem[tid + 2];
    __syncthreads();
    smem[tid] += smem[tid + 1];
    return smem[tid];
}

extern "C" __global__ void kernel_entry(const float* values, const int* row_indices, const int* col_indices, float* output, int num_rows, int num_cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    float sum = 0.0f;
    __shared__ float smem[32];

    int start = row_indices[row];
    int end = row_indices[row + 1];

    for (int i = start; i < end; ++i) {
        int col = col_indices[i];
        if (col >= num_cols) continue;

        int tid = threadIdx.x;
        smem[tid] = values[i];
        __syncthreads();

        float prefixSum = warpPrefixSum(smem, tid);
        if (tid == 31) {
            sum += prefixSum;
        }
    }

    __shared__ float global_sums[32];
    int global_tid = threadIdx.x % 32;
    global_sums[global_tid] = sum;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (global_tid < s) {
            global_sums[global_tid] += global_sums[global_tid + s];
        }
        __syncthreads();
    }

    int global_row = blockIdx.x * blockDim.x + threadIdx.y * blockDim.x * gridDim.x;
    if (global_row < num_rows && global_tid == 0) {
        output[row] = global_sums[0];
    }
}
