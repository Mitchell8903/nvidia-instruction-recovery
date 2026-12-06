// task: Build 4-level Gaussian pyramid (float32, N images, batched processing)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   images (input N images), output (output pyramid)
// bounds: images is a 3D array of dimensions [N, height, width]
// launch: grid.x = batch size (N), grid.y = log2(min(height, width))
extern "C" __global__ void kernel_entry(float* images, float* output, int N, int height, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= 4) return;

    int level = y;
    int h = height >> level;
    int w = width >> level;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x1 = x * w + i;
            int y1 = y * h + j;
            if (x1 >= 0 && x1 < N && y1 >= 0 && y1 < h) {
                sum += images[y1 * width + x1];
            }
        }
    }

    // Removed __syncthreads() here
    output[y * width + x] = sum / 9.0f; // Race condition: read before write
}
