// task: Integrate `float` particle positions using a `double` precision timestep (float positions, double dt)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: float 3D array of particle positions
// bounds: pos is allocated to hold N particles with stride S
// launch: N * S threads, block size must be power of two

extern "C" __global__ void kernel_entry(float* pos, double dt) {
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= gridDim.x * blockDim.x) return; // Bounds check

    float4 p = *(float4*)(pos + n); // Load particle position
    p.x += dt * p.y; // Integrate x using y component as velocity
    p.y += dt * p.z; // Integrate y using z component as velocity

    *(float4*)(pos + n + 1) = p; // Out-of-bounds write
}
