// task: Query 2D grid index for points (int, neighbor search in adjacent cells)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input data
// bounds: x is a 2D array with dimensions width x height
// launch: at least one thread per element in the 2D grid

__device__ float calculateDistance(int x1, int y1, int x2, int y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* x, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int xIdx = idx % width;
    int yIdx = idx / width;

    if (xIdx >= 0 && xIdx < width && yIdx >= 0 && yIdx < height) {
        float distance = calculateDistance(xIdx, yIdx, xIdx + 1, yIdx);
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        // Perform operations with distance
    }
}
