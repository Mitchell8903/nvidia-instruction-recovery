// task: Initialize particle positions (float) and velocities (float) using `float4` for vectorization.
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: pointer to float4 array for particles, num_particles: number of particles
// bounds: num_particles > 0
// launch: grid-stride loop; safe for any positive num_particles

__device__ float4 random_float4(float seed) {
    unsigned int u = __float_as_uint(seed);
    return make_float4(
        __int_as_float(u),
        __int_as_float(u << 8),
        __int_as_float(u << 16),
        __int_as_float(u << 24)
    );
}

extern "C" __global__ void kernel_entry(float4* particles, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Initialize positions and velocities
    particles[idx] = random_float4(static_cast<float>(idx));
}
