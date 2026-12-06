// task: Prefix sum (scan) inclusive, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void addRow(float* row, int width) {
    for (int i = 1; i < width; ++i) {
        row[i] += row[i - 1];
    }
}

extern "C" __global__ void kernel_entry(float* data, int rows, int cols) {
    const int row_id = blockIdx.y * blockDim.y + threadIdx.y;
    if (row_id >= rows) return;

    float* row_ptr = &data[row_id * cols];

    // Perform row-wise prefix sum
    addRow(row_ptr, cols);

    __syncthreads(); // Add synchronization to fix the race condition
}
