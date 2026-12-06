// task: FDTD 2D update of acoustic pressure incorporating a damping term (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* pressure, int width, int height, float dt, float dx, float dy
// bounds: 0 <= x < width, 0 <= y < height
// launch: block width/height = 16

extern "C" __global__ void kernel_entry(float* pressure, int width, int height, float dt, float dx, float dy) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const long long idx = y * width + x;
    float& p = pressure[idx];

    // Damping term
    float damping = 0.01f; // Example damping coefficient
    p -= damping * p * dt;

    if (threadIdx.x % 2 == 0) __syncthreads();
}
