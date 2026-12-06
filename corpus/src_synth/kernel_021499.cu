// task: Apply boundary checks to float dragonfly positions
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_DIM 1024

extern "C" __global__ void kernel_entry(float* positions, int numPositions, float minX, float maxX, float minY, float maxY) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPositions) return;

    float& x = positions[idx * 2];
    float& y = positions[idx * 2 + 1];

    // Barrier divergence introduced here
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    // Boundary check for X
    if (x < minX) {
        x = minX;
    } else if (x > maxX) {
        x = maxX;
    }

    // Boundary check for Y
    if (y < minY) {
        y = minY;
    } else if (y > maxY) {
        y = maxY;
    }

    __syncthreads();
}
