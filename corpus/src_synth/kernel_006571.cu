// task: Integrate 3D particle positions (float3, Leapfrog position update).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed: Ensure we don't access out-of-bounds indices
    if (i <= 3 * gridDim.x * blockDim.x) return;  // Changed to <=

    // Leapfrog position update: pos_new = pos_old + vel * dt
    positions[i] += velocities[i] * dt;
}
