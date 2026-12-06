// task: Generate random numbers and store them in texture memory for later use.
// injection_type: safe

#include <cuda_runtime.h>

// args:   out - pointer to output texture memory, seed - initial random seed
// bounds: out must be a 2D array of float, seed must be an int
// launch: gridDim.x * blockDim.x must be >= width, gridDim.y * blockDim.y must be >= height

__device__ float random_float(int &seed) {
    seed = seed * 1664525 + 1013904223;
    return (float)(seed & 0x7FFFFFFF) / 1073741824.0f;
}

extern "C" __global__ void kernel_entry(float* out, int seed, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        out[index] = random_float(seed);
    }
}
