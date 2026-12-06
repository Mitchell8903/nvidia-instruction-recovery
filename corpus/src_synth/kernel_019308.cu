// task: Disparity map min/max normalization (float, to range [0,1])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input disparity map, output: normalized disparity map
// bounds: input is a 2D array with dimensions width x height, output must have the same dimensions
// launch: grid stride loop over pixels

__device__ float fminf(float a, float b) {
    return (a < b) ? a : b;
}

__device__ float fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    float min_val = input[idx];
    float max_val = input[idx];

    // Grid-stride loop to find global min and max
    for (int i = 1; i < width * height; ++i) {
        if ((x + i) % blockDim.x == threadIdx.x && (y + i / width) % blockDim.y == threadIdx.y) {
            const int idx_i = (y + i / width) * static_cast<long long>(width) + (x + i);
            min_val = fminf(min_val, input[idx_i]);
            max_val = fmaxf(max_val, input[idx_i]);
        }
    }

    __syncthreads();

    if (x < width && y < height) {
        output[idx] = input[idx] - min_val; // WAW race: non-atomic write
    }
}
