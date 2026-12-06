// task: Generate samples for Monte Carlo path tracing (float, acquire random numbers per pixel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pixels - output array to store the color samples
// bounds: pixels is allocated with width * height elements
// launch: grid size = (width + blockDim.x - 1) / blockDim.x, block size = blockDim.x

__device__ float random_float(float seed) {
    return fmod(seed * 12345.6789f, 1.0f);
}

extern "C" __global__ void kernel_entry(float* pixels, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float seed = static_cast<float>(y * width + x);
    float r = random_float(seed);

    // Inject WAW data race
    pixels[y * width + x] = r;  // Remove atomicWrite and conditional guard
}
