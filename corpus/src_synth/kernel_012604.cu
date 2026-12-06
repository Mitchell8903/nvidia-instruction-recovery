// task: Compute column-wise mode of sparse matrix (CSC, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* col_ind, int* row_ptr, int rows, int cols) {
    // args:   data - CSC matrix values, col_ind - column indices of non-zero elements, row_ptr - row pointers, rows - number of rows in the matrix, cols - number of columns in the matrix
    // bounds: 0 <= i < rows for data[i], col_ind[i], row_ptr[row] where i is within the range of data array; 0 <= j < cols for col_ind[j]
    // launch: grid stride loop over rows, each thread handles one column

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= cols) return;

    float mode = data[row_ptr[tid]];
    int count = 1;
    int max_count = 1;

    for (int i = row_ptr[tid] + 1; i < row_ptr[tid + 1]; ++i) {
        if (data[i] == mode) {
            ++count;
        } else if (count > max_count) {
            max_count = count;
            mode = data[i];
            count = 1;
        }
    }

    __shared__ float shared_mode[32];
    int s_idx = threadIdx.x % 32;

    shared_mode[s_idx] = (s_idx == 0) ? mode : 0.0f;

    for (int stride = 16; stride > 0; stride >>= 1) {
        if (s_idx < stride) {
            shared_mode[s_idx] = max(shared_mode[s_idx], shared_mode[s_idx + stride]);
        }
    }

    // Removed __syncthreads() here
    if (threadIdx.x == 0 && blockIdx.x * blockDim.x + threadIdx.x < cols) {
        data[blockIdx.x * blockDim.x + threadIdx.x] = shared_mode[0];
    }
}
