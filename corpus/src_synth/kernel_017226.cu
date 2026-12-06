// task: Compute smooth particle position for rendering (float3 particle_pos, float radius, float smoothing_kernel)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particle_pos: float3, radius: float, smoothing_kernel: float
// bounds: none, assumes 1D array of particles
// launch: grid-stride loop with 1 block per particle

extern "C" __global__ void kernel_entry(float3 *particle_pos, float radius, float smoothing_kernel) {
    long long index = blockIdx.x;
    if (index >= gridDim.x) return;

    int stride = blockDim.x * gridDim.x;
    for (long long i = index; i < particle_pos->x; i += stride) {
        // Calculate distance to other particles
        float dx = particle_pos[i + 1].x - particle_pos[i].x;
        if (dx < -radius || dx > radius) continue;

        // Smooth kernel function
        float w = smoothing_kernel * (1.0f - dx / radius);
        __syncthreads(); // Missing barrier here
        particle_pos[i].y += w * particle_pos[i + 1].y;
    }
}
