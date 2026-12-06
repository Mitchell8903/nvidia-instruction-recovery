// task: Aggregate MC path maximum values into a block-local array (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   paths: input array of MC path max values, stride: number of elements per path
// bounds: paths is at least (blockDim.x * blockDim.y) long
// launch: one block for each row in the 2D array, with blockDim.x and blockDim.y set to the number of columns and rows respectively

__device__ float reduceMax(float a, float b) {
    return max(a, b);
}

extern "C" __global__ void kernel_entry(float *paths, float *max_values, int stride) {
    const long long idx = blockIdx.x + blockDim.x * blockIdx.y;
    if (idx >= stride) return;

    extern __shared__ float s_max[];
    s_max[threadIdx.y * blockDim.x + threadIdx.x] = paths[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            // Injected WAW data race
            s_max[threadIdx.y * blockDim.x + threadIdx.x] = reduceMax(s_max[threadIdx.y * blockDim.x + threadIdx.x], paths[idx]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        max_values[blockIdx.y] = s_max[threadIdx.y * blockDim.x];
    }
}
