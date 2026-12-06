// task: Evaluate collision state for multiple robot links against a single BVH (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - float4* of robot link positions in global frame, num_links - int
// bounds: positions is aligned to 16 bytes, num_links > 0
// launch: (num_links + threadsPerBlock - 1) / threadsPerBlock blocks, threadsPerBlock must be a power of 2 <= 512

__device__ bool check_collision(float4 pos, float* bvh) {
    // BVH collision detection logic here
    // Example: simple AABB check for simplicity
    if (pos.x < bvh[0] || pos.x > bvh[1]) return false;
    if (pos.y < bvh[2] || pos.y > bvh[3]) return false;
    if (pos.z < bvh[4] || pos.z > bvh[5]) return false;
    return true;
}

extern "C" __global__ void kernel_entry(float4* positions, int num_links, float* bvh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_links) return;

    float4 pos = positions[idx];
    bool collision = check_collision(pos, bvh);
    // Output result or perform further operations
}
