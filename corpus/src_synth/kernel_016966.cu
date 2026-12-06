// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and fixed boundaries, using `int32_t` for state.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int32_t calculate_majority(int32_t* states, int row, int col, int width, int height) {
    int count[2] = {0, 0};
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int x = row + i, y = col + j;
            if (x >= 0 && x < height && y >= 0 && y < width) {
                count[states[x * width + y]]++;
            }
        }
    }
    return count[0] > count[1];
}

extern "C" __global__ void kernel_entry(int32_t* in, int32_t* out, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    // Introduce oob_read vulnerability
    out[row * width + col] = calculate_majority(in, row, col, width, height);
}
