// task: Index of maximum element in a row (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int idx_max(float *row, int n) {
    float max_val = -__FLT_MAX__;
    int max_idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (row[i] > max_val) {
            max_val = row[i];
            max_idx = i;
        }
    }
    return max_idx;
}

extern "C" __global__ void kernel_entry(float *data, int rows, int cols, int *result) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row < rows) {
        int idx = idx_max(&data[row * cols], cols);
        __syncthreads(); // Missing synchronization barrier
        result[row] = idx;
    }
}
