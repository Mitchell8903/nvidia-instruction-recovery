// task: Compute heuristic for A* (Euclidean distance, float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* grid, float* heuristic, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;

    heuristic[idx] = sqrtf(static_cast<float>(x * x + y * y));
}
