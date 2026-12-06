// task: Global alignment best path reconstruction (int, warp-level max reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* scores, int* path, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int max_val = INT_MIN;
    int max_col = -1;

    for (int col = 0; col < cols; ++col) {
        if (scores[row * cols + col] > max_val) {
            max_val = scores[row * cols + col];
            max_col = col;
        }
    }

    __syncthreads(); // Add this synchronization barrier here
    path[row] = max_col;
}
