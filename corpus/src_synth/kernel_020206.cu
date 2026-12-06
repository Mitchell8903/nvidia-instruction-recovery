// task: Generate a 2D heat map of particle density (float, 2D grid, Gaussian smear)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: float* - input particles' positions and weights (x, y, weight)
// bounds: particles size is at least width * height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float y, float sigmaX, float sigmaY) {
    return exp(-(x * x / (2.0f * sigmaX * sigmaX) + y * y / (2.0f * sigmaY * sigmaY)));
}

extern "C" __global__ void kernel_entry(float* particles, float* heatmap, int width, int height, int numParticles, float sigmaX, float sigmaY) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    heatmap[y * width + x] = 0.0f; // Removed __syncthreads() here

    for (int i = 0; i < numParticles; ++i) {
        float px = particles[i * 3];
        float py = particles[i * 3 + 1];
        float weight = particles[i * 3 + 2];

        if (px >= width || py >= height) {
            continue;
        }

        float dx = x - px;
        float dy = y - py;

        heatmap[y * width + x] += gaussian(dx, dy, sigmaX, sigmaY) * weight; // Write before read
    }
}
