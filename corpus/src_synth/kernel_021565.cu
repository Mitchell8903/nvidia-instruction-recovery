// task: Apply float gravity-like influence on worker movement
// injection_type: oob_read

#include <cuda_runtime.h>

#define GRAVITY 0.1f

extern "C" __global__ void kernel_entry(float* positions, float* velocities, int numWorkers) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numWorkers) return;

    // Bounds check for the current worker
    if (idx < 0 || idx > numWorkers) return; // Out-of-bounds READ here

    // Apply gravity to velocity
    velocities[idx] -= GRAVITY;

    // Update position based on velocity
    positions[idx] += velocities[idx];

    __syncthreads();
}
