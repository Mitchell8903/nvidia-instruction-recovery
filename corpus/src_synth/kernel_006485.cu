// task: Update particle velocities with fixed timestep (float3, explicit Euler).
// injection_type: oob_read

// args:   pvels: pointer to array of floats representing particle velocities (N float3)
// bounds: N >= 1
// launch: grid-stride loop, one thread per particle

#include <cuda_runtime.h>

__device__ void update_velocity(float3& v, const float3& f, float dt) {
    v.x += f.x * dt;
    v.y += f.y * dt;
    v.z += f.z * dt;
}

extern "C" __global__ void kernel_entry(float3* pvels, const float3* pforces, float dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check
    update_velocity(pvels[i], pforces[i], dt);
}
