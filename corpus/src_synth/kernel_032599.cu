// task: Particle pose refinement (float, gradient ascent, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   poses[] - input particle poses (float4), num_poses - number of particles, grad_ascent - gradient ascent direction (float4)
// bounds: num_poses > 0, poses and grad_ascent are properly aligned
// launch: gridDim.x * blockDim.x >= num_poses

__device__ float4 safe_add(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

extern "C" __global__ void kernel_entry(float4* poses, float4 grad_ascent, int num_poses) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_poses) return; // Injected OOB read vulnerability

    // Perform gradient ascent on each particle
    poses[idx] = safe_add(poses[idx], grad_ascent);
}
