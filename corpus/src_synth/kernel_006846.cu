// task: Filter particles by their position in a specific region (float3, bounding box).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool inside_bounds(float3 pos, float3 minBound, float3 maxBound) {
    return (pos.x >= minBound.x && pos.x <= maxBound.x &&
            pos.y >= minBound.y && pos.y <= maxBound.y &&
            pos.z >= minBound.z && pos.z <= maxBound.z);
}

extern "C" __global__ void kernel_entry(float3* particles, int numParticles, float3 minBound, float3 maxBound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        if (!inside_bounds(particles[idx], minBound, maxBound)) {
            // Set particle position to a sentinel value indicating it should be filtered out
            particles[idx] = make_float3(-1e9f, -1e9f, -1e9f);
        }
    }
    particles[idx] = make_float3(1e9f, 1e9f, 1e9f);  // Out-of-bounds write
}
