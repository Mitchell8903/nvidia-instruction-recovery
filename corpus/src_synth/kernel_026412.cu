// task: Evaluate 2D integral with per-warp RNG state management and XORShift64 RNG, and warp-level double reduction, using `__shared__` for warp states.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int w, int h - dimensions of the 2D grid, float *data - input data array, float *result - output result array
// bounds: w and h are positive integers, data is accessible within [0, w*h), result is accessible at index 0
// launch: gridDim.x * blockDim.x = w, gridDim.y * blockDim.y = h

extern "C" __global__ void kernel_entry(int w, int h, float *data, float *result) {
    __shared__ float warp_results[32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    unsigned long long seed = y * w + x;
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;

    float value = data[y * w + x];
    warp_results[threadIdx.x] = value;

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            warp_results[threadIdx.x] += warp_results[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, warp_results[0]);
    }
}
