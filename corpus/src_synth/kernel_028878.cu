// task: Generate 2D buffer around point (float, circular approximation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* buffer, int width, int height, float radius, float centerX, float centerY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float sharedBuffer[16][16];
    int sx = threadIdx.x % 16;
    int sy = threadIdx.y % 16;

    if (sx == 0 && sy == 0) {
        sharedBuffer[sy][sx] = distance(x, y, centerX, centerY);
    }
    __syncthreads();

    float maxDistance = sharedBuffer[7][7];
    for (int i = 0; i < 16; ++i) {
        if (sharedBuffer[i][sy] > maxDistance) maxDistance = sharedBuffer[i][sy];
        if (sharedBuffer[sx][i] > maxDistance) maxDistance = sharedBuffer[sx][i];
    }
    
    // Introduce divergent_thread vulnerability
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    if (tid < 256) {
        __syncthreads();
    }

    float color = maxDistance <= radius ? 1.0f : 0.0f;
    buffer[y * width + x] = color;
}
