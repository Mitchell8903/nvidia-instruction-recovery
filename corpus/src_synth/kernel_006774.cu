// task: Update particle positions and velocities with a stiff potential (float3, constraint).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p_pos[3*N]: particle positions, float3 array of N particles
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* p_pos, const int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 pos = {p_pos[idx*3], p_pos[idx*3+1], p_pos[idx*3+2]};
    // Update position and velocity based on stiff potential
    // Example: simple harmonic oscillator
    pos.x += -1.0f * pos.x;  // Stiff potential example
    pos.y += -1.0f * pos.y;
    pos.z += -1.0f * pos.z;

    p_pos[idx*3] = pos.x;
    p_pos[idx*3+1] = pos.y;
    p_pos[idx*3+2] = pos.z;
}
