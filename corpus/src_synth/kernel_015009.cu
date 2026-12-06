// task: Propagate particles using an explicit Euler method (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos[3*N]: input particle positions, out[3*N]: output particle positions, dt: time step, N: number of particles
// bounds: 0 <= i < N for particle indices
// launch: blockIdx.x * blockDim.x + threadIdx.x < N

__device__ float4 propagate_particle(float3 pos, float3 vel, float dt) {
    return make_float4(pos.x + vel.x * dt, pos.y + vel.y * dt, pos.z + vel.z * dt, 0.0f);
}

extern "C" __global__ void kernel_entry(float* out, const float* pos, const float* vel, float dt, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < N) {
        float4 newPos = propagate_particle(make_float3(pos[i*3], pos[i*3+1], pos[i*3+2]), make_float3(vel[i*3], vel[i*3+1], vel[i*3+2]), dt);
        out[i*3]     = __saturatef(newPos.x);
        out[i*3+1]   = __saturatef(newPos.y);
        out[i*3+2]   = __saturatef(newPos.z);
    }
}
