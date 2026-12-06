// task: Calculate total SPH density of the system (float, sum over particles).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* densities, float* positions, const int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    float density = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (i == idx) continue;

        float dx = positions[idx * 3] - positions[i * 3];
        float dy = positions[idx * 3 + 1] - positions[i * 3 + 1];
        float dz = positions[idx * 3 + 2] - positions[i * 3 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist > 0.0f) {
            density += 1.0f / (dist * dist);
        }
    }

    densities[idx] = density; // Removed __syncthreads()
}
