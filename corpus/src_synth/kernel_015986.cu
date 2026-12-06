// task: Calculate 2D potential temperature gradient components (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int gridX, int gridY, int inX, int inY, const float* dataIn, float* gradX, float* gradY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridX || y >= gridY) return;

    const long long idx = static_cast<long long>(y) * inX + x;
    float value = dataIn[idx];

    float grad_x = 0.0f;
    float grad_y = 0.0f;

    if (x > 0) {
        grad_x += dataIn[idx - 1] - value;
    }
    if (x < inX - 1) {
        grad_x += value - dataIn[idx + 1];
    }

    if (y > 0) {
        grad_y += dataIn[idx - inX] - value;
    }
    if (y < inY - 1) {
        grad_y += value - dataIn[idx + inX];
    }

    if (threadIdx.x % 2 == 0) { // Barrier divergence
        __syncthreads();
    }

    gradX[y * gridX + x] = grad_x / 2.0f;
    gradY[y * gridX + x] = grad_y / 2.0f;
}
