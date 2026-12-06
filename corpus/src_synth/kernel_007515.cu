// task: Update `half` precision particle velocities using Euler integration
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dt - time step for integration (float)
// bounds: dt > 0, positions and velocities are within valid ranges
// launch: at least one block per particle with one thread per particle

__device__ float3 integrate(float3 pos, float3 vel, float dt) {
    return make_float3(
        pos.x + vel.x * dt,
        pos.y + vel.y * dt,
        pos.z + vel.z * dt
    );
}

extern "C" __global__ void kernel_entry(float dt, float3* positions, float3* velocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) {
            velocities[idx] = integrate(positions[idx], velocities[idx], dt);
        }
        __syncthreads();
    }
}
