// task: Find global minima in a 2D `int` grid
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* input, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int min_val = input[y * width + x];
    for (int i = 1; i < width; ++i) {
        const int val = input[y * width + (x + i)];
        if (val < min_val) {
            min_val = val;
        }
    }
    for (int j = 1; j < height; ++j) {
        const int val = input[(y + j) * width + x];
        if (val < min_val) {
            min_val = val;
        }
    }

    __shared__ int shared_min[32];
    shared_min[threadIdx.x] = min_val;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_min[threadIdx.x] = min(shared_min[threadIdx.x], shared_min[threadIdx.x + s]);
        }
    }

    if (threadIdx.x == 0) {
        output[blockIdx.y * gridDim.x + blockIdx.x] = shared_min[0];
    }
}
