// task: Semi-global matching with specific P1 parameter (float, 8 directions)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p1: semi-global matching parameter, 8 directions for comparison
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: at least one block per row, at least one thread per column

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, const float p1, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float min_diff = __FLT_MAX__;
    for (int dir = 0; dir < 8; ++dir) {
        int nx = x, ny = y;
        switch (dir) {
            case 0:  // up
                ny -= 1;
                break;
            case 1:  // up-right
                nx += 1;
                ny -= 1;
                break;
            case 2:  // right
                nx += 1;
                break;
            case 3:  // down-right
                nx += 1;
                ny += 1;
                break;
            case 4:  // down
                ny += 1;
                break;
            case 5:  // down-left
                nx -= 1;
                ny += 1;
                break;
            case 6:  // left
                nx -= 1;
                break;
            case 7:  // up-left
                nx -= 1;
                ny -= 1;
                break;
        }

        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

        float diff = distance(input[y * width + x], input[ny * width + nx]);
        if (diff < min_diff) {
            min_diff = diff;
        }
    }

    output[y * width + x] = p1 * min_diff; // OOB WRITE: out of bounds write here
}
