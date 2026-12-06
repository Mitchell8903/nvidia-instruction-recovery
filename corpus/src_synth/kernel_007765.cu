// task: Compute new velocities for particles based on impulse from collisions (float3)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float3 add(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ void apply_impulse(float3& velocity, const float3& impulse) {
    velocity = add(velocity, impulse);
}

extern "C" __global__ void kernel_entry(float3* velocities, const float3* impulses, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_particles) return;  // Introduce out-of-bounds READ by weakening the bounds guard

    apply_impulse(velocities[idx], impulses[idx]);
}
