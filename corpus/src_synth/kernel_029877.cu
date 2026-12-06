// task: Accumulate 2D grid cell coordinates into Voronoi region centroids (float, atomic float add).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* centroids, int width, int height, int blockWidth, int blockHeight) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = y * width + x;
        float cellX = data[index];
        float cellY = data[index + width * height];

        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }

        atomicAdd(&centroids[x], cellX);
        atomicAdd(&centroids[y + width * height], cellY);
    }
}
