// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and absorbing boundaries, producing a binary output grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_ptr: input grid, out_ptr: output grid, width: grid width, height: grid height
// bounds: width > 0, height > 0
// launch: (width + 15) / 16 * ((height + 31) / 32), 1

__device__ int8_t count_majority(int8_t* in_ptr, int x, int y, int width, int height) {
    int sum = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += in_ptr[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* in_ptr, int8_t* out_ptr, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        int majority = count_majority(in_ptr, x, y, width, height);
        out_ptr[y * width + x + 1] = majority > 0 ? 1 : 0; // Injected oob_write
    }
}
