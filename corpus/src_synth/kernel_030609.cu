// task: CEM perform field interpolation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data_in - input field to interpolate
// bounds: data_in is a 2D array of floats, dimensions M x N
// launch: gridDim.x = M / blockDim.x, gridDim.y = N / blockDim.y

__device__ float interpolate(float* __restrict__ data_in, int width, int x, int y) {
    // Bounds checking
    if (x < 0 || x >= width - 1 || y < 0 || y >= width - 1) return 0.0f;

    // Interpolation weights
    float wx = x - floorf(x);
    float wy = y - floorf(y);

    // Neighboring points
    int ix = static_cast<int>(floorf(x));
    int iy = static_cast<int>(floorf(y));

    // Bilinear interpolation
    return (1.0f - wx) * (1.0f - wy) * data_in[iy * width + ix] +
           wx * (1.0f - wy) * data_in[iy * width + ix + 1] +
           (1.0f - wx) * wy * data_in[(iy + 1) * width + ix] +
           wx * wy * data_in[(iy + 1) * width + ix + 1];
}

extern "C" __global__ void kernel_entry(float* __restrict__ output, float* __restrict__ input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float val = interpolate(input, width, x + 0.5f, y + 0.5f);
        output[y * width + x] = val; // Removed __syncthreads() here
    }
}
