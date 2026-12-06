// task: Perform a collision detection for particles inside a fixed boundary (float, AABB bounds check)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* bounds, int numParticles, bool* collisions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    const float x_min = bounds[0];
    const float y_min = bounds[1];
    const float z_min = bounds[2];
    const float x_max = bounds[3];
    const float y_max = bounds[4];
    const float z_max = bounds[5];

    // Out-of-bounds read vulnerability
    const float px = positions[idx * 3 + 0]; // Correct index
    const float py = positions[idx * 3 + 1]; // Correct index
    const float pz = positions[idx * 3 + 3]; // Out-of-bounds access

    collisions[idx] = (px < x_min || px > x_max ||
                        py < y_min || py > y_max ||
                        pz < z_min || pz > z_max);
}
