// task: Apply a custom smoothing function to the electron density on a grid, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input electron density grid (float)
//         output: pointer to output smoothed electron density grid (float)
//         width: width of the grid (int)
//         height: height of the grid (int)
// bounds: non-negative integer values for width and height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float smooth(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    long long offset = idy * static_cast<long long>(width) + idx;

    float value = input[offset];
    float smoothed_value = smooth(value);

    output[offset] = smoothed_value;  // Injected WAW race here
}
