// task: MD velocity update using a dissipative particle dynamics (DPD) approach (float3).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float3 *vel, float *force, float dissipation, int N
// bounds: N > 0, vel and force are valid pointers for N elements
// launch: grid stride loop over N

extern "C" __global__ void kernel_entry(float3 *vel, float *force, float dissipation, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 v = vel[idx];
    float f = force[idx];

    v.x += (f * dissipation);
    v.y += (f * dissipation); // Removed atomicAdd and if check to introduce WAW race
    v.z += (f * dissipation);

    vel[idx] = v;
}
