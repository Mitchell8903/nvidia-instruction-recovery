// task: Windowed sum of IxIt product (float, 3x3 window, shared memory tiling)
// injection_type: waw_data_race

// args:   input: float* - input array; width: int - width of input array; height: int - height of input array;
// bounds: width and height must be multiples of 3; grid stride loops are used, so no additional checks needed.
// launch: kernel should be launched with block size (18, 18, 1) and grid size (width/36, height/36, 1)

#include <cuda_runtime.h>

__device__ float windowed_sum(float* input, int width, int height, int x, int y) {
    __shared__ float sdata[9];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load data into shared memory
    int in_index = (y * width + x);
    if ((x < width) && (y < height)) {
        sdata[ty * 3 + tx] = input[in_index];
    } else {
        sdata[ty * 3 + tx] = 0.0f;
    }
    __syncthreads();

    // Perform windowed sum
    float result = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int ix = tx + dx;
            int iy = ty + dy;
            if ((ix >= 0) && (iy >= 0) && (ix < 3) && (iy < 3)) {
                result += sdata[iy * 3 + ix]; // Removed atomicAdd, replaced with plain non-atomic write
            }
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if ((x < width) && (y < height)) {
        float ix_it_product = windowed_sum(input, width, height, x, y);
        output[y * width + x] = ix_it_product; // Removed if (threadIdx.x == 0)
    }
}
