// task: 2D inverse DWT for color image components (float, Db2, RGB)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output image data, width - image width, height - image height
// bounds: width and height must be powers of 2
// launch: grid stride loop over blocks; each thread processes one pixel

__device__ float invDWT(float a, float b, float c, float d) {
    return (a + c) * 0.5f + ((b - d) * 0.70710678f);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float a = data[idx];
    float b = data[idx + width / 4];
    float c = data[idx + width / 2];
    float d = data[idx + width * 3 / 4];

    // Inject WAW race by removing the if (threadIdx.x == 0) guard
    data[idx] = invDWT(a, b, c, d);
    data[idx] += 1.0f; // Different value written by each thread
}
