// task: Compute column-wise median of sparse matrix (CSC, float, approximate)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* data,
    const int* col_indices,
    const int* row_offsets,
    float* medians,
    int rows,
    int cols
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;

    float sum[256];
    int count[256];

    __shared__ float shared_sum[256];
    __shared__ int shared_count[256];

    for (int i = 0; i < 256; ++i) {
        sum[i] = 0.0f;
        count[i] = 0;
    }

    __syncthreads();

    for (int row = row_offsets[col]; row < row_offsets[col + 1]; ++row) {
        int global_index = col_indices[row];
        if (global_index >= rows) continue;

        sum[threadIdx.x % 256] += data[row]; // Injected WAW race here
        count[threadIdx.x % 256]++;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum[threadIdx.x] += sum[threadIdx.x + s];
            count[threadIdx.x] += count[threadIdx.x + s];
        }
        __syncthreads();
    }

    shared_sum[threadIdx.x] = sum[0];
    shared_count[threadIdx.x] = count[0];

    __syncthreads();

    if (threadIdx.x == 0) {
        int median_index = shared_count[0] / 2;
        float lower_bound = 0.0f, upper_bound = 0.0f;

        for (int i = 1; i < blockDim.x; ++i) {
            lower_bound += shared_sum[i - 1];
            if (lower_bound >= median_index) {
                upper_bound = shared_sum[i];
                break;
            }
        }

        medians[col] = (lower_bound + upper_bound) / 2.0f;
    }

    __syncthreads();
}
