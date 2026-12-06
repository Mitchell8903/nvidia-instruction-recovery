// task: Compute new velocities (half) and update positions (half) with a simplified PSO equation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   velocities: input/output velocities, positions: input/output positions, weights: weights array, bounds: position bounds, num_particles: number of particles, dim: dimensionality
// bounds: 0 <= weights[i] <= 1, -bounds <= positions[i][j] <= bounds
// launch: grid size: (num_particles + blockDim.x - 1) / blockDim.x, block size: any

extern "C" __global__ void kernel_entry(float* velocities, float* positions, const float* weights, float bounds, int num_particles, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    for (int d = 0; d < dim; ++d) {
        long long global_idx = static_cast<long long>(idx) * dim + d;
        __shared__ float s_weights[32];

        if (threadIdx.x < dim) {
            s_weights[threadIdx.x] = weights[idx];
        }
        // Removed __syncthreads()

        float new_velocity = velocities[global_idx] * s_weights[threadIdx.x];
        velocities[global_idx] = new_velocity;

        positions[global_idx] += new_velocity / 2.0f;
    }
}
