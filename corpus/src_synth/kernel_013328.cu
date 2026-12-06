// task: Perlin noise 2D evaluation for texture generation (float2 to float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input x coordinate in pixels, y - input y coordinate in pixels, seed - random seed for reproducibility
// bounds: 0 <= x < width, 0 <= y < height, 0 <= seed < 2^32
// launch: one block per pixel

__device__ float rand(float seed) {
    return fmod(fmod(seed * 123.456789f, 1234567.89f), 1.0f);
}

__device__ float noise(float x, float y, int seed) {
    int xi = floor(x);
    int yi = floor(y);
    int r = seed + xi * xi + yi * yi;
    return rand(r);
}

extern "C" __global__ void kernel_entry(float* output, const float2* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float nx = noise(x, y, 1);
        float ny = noise(x + 0.5f, y, 2); // Out-of-bounds read here
        float nw = noise(x, y + 0.5f, 3);
        float ne = noise(x + 0.5f, y + 0.5f, 4);

        output[y * width + x] = (nx + ny + nw + ne) / 4.0f;
    }
}
