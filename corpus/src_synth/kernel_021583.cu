// task: Apply float reflective boundary conditions for N-dimensional particles
// injection_type: safe

#include <cuda_runtime.h>

__device__ float reflect(float value, float min, float max) {
    if (value < min) {
        return 2 * min - value;
    } else if (value > max) {
        return 2 * max - value;
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* positions, int dim, float min, float max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    positions[idx] = reflect(positions[idx], min, max);
}
