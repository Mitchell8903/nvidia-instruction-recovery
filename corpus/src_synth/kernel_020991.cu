// task: Initialize 2D grid environment cells to zero (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   env: pointer to the 2D environment array, width: width of the environment, height: height of the environment
// bounds: width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x blocks along x, (height + blockDim.y - 1) / blockDim.y blocks along y

extern "C" __global__ void kernel_entry(int8_t* env, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y <= height) {  // Modified to introduce out-of-bounds write
        long long index = static_cast<long long>(y) * width + x;
        env[index] = 0;  // Writing one past the allocated range
    }
}
