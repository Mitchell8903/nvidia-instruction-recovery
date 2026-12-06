// task: Compute pressure forces in a particle system based on distance (float, repulsion force based on density)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions: float* - particle positions, density: float - repulsion coefficient, output: float* - pressure forces
// bounds: positions has at least num_particles elements, density is non-negative
// launch: gridDim.x * blockDim.x must be >= num_particles

extern "C" __global__ void kernel_entry(float* positions, float density, float* output, int num_particles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_particles) return;

    float force = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (i != index) {
            float dx = positions[4 * index] - positions[4 * i];
            float dy = positions[4 * index + 1] - positions[4 * i + 1];
            float dz = positions[4 * index + 2] - positions[4 * i + 2];
            float distSquared = dx * dx + dy * dy + dz * dz;
            if (distSquared > 0.0f) {
                float dist = sqrtf(distSquared);
                force += density / distSquared;
            }
        }
    }

    // Removed __syncthreads()
    output[index] = force; // Race condition here
}
