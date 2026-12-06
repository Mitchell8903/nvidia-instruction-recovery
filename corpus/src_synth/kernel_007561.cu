// task: Compute density using texture memory for particle positions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: array of particle positions [float4]
// bounds: pos is accessed with idx in [0, num_particles)
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(float4 *pos, float *density, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    float sum_density = 0.0f;
    for (int i = 0; i <= num_particles; ++i) { // oob_write here
        float4 p = pos[i]; // out-of-bounds access here
        float dx = pos[idx].x - p.x;
        float dy = pos[idx].y - p.y;
        float dz = pos[idx].z - p.z;
        float distance_squared = dx * dx + dy * dy + dz * dz;

        // Avoid division by zero
        if (distance_squared != 0.0f) {
            sum_density += 1.0f / sqrtf(distance_squared);
        }
    }

    density[idx] = sum_density;
}
