// task: Compute the stress divergence for viscoelastic fluids (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: velocity field (float3*), f: force field (float3*), density: float, dt: float
// bounds: None, assumes continuous memory and valid input pointers
// launch: (nBlocksX * gridDim.x) x (blockSize * blockDim.x)
extern "C" __global__ void kernel_entry(float3* u, float3* f, float density, float dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float3 velocity = u[idx];
    const float3 force = f[idx];

    // Compute stress divergence for viscoelastic fluids
    float3 stress_divergence;
    stress_divergence.x = density * (force.x - dt * (velocity.y * velocity.z - velocity.z * velocity.y));
    stress_divergence.y = density * (force.y - dt * (velocity.z * velocity.x - velocity.x * velocity.z));
    stress_divergence.z = density * (force.z - dt * (velocity.x * velocity.y - velocity.y * velocity.x));

    // Write back the result
    f[idx] = stress_divergence;
}
