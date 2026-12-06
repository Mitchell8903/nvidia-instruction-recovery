// task: Apply absorbing boundaries (float) by setting velocity to zero for out-of-bounds particles.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   velocity: float*, position: float*, bounds: float4, numParticles: int
// bounds: bounds.x = xmin, bounds.y = xmax; bounds.z = ymin, bounds.w = ymax
// launch: gridDim.x * blockDim.x >= numParticles

extern "C" __global__ void kernel_entry(float* velocity, float* position, float4 bounds, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        float x = position[2 * idx];
        float y = position[2 * idx + 1];

        if (x < bounds.x || x > bounds.y || y < bounds.z || y > bounds.w) {
            velocity[2 * idx] = 0.0f;
            // Removed __syncthreads()
        }
    }
}
