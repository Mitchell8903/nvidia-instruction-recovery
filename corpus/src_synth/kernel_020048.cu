// task: Evaluate screened Coulomb potential (float, exponential decay).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q1: charge of particle 1
//         q2: charge of particle 2
//         r:  distance between particles
// bounds: q1, q2, r are valid floats and r > 0
// launch: grid-stride loop over all pairs (i, j) with i <= j

__device__ float screened_coulomb(float q1, float q2, float r, float decay_constant) {
    if (r == 0.0f) return 0.0f; // Avoid division by zero
    return q1 * q2 * exp(-decay_constant * r) / r;
}

extern "C" __global__ void kernel_entry(float* output, const float* charges, const float* distances, const float decay_constant, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        for (int j = idx; j < num_particles; ++j) {
            output[idx * num_particles + j] = screened_coulomb(charges[idx], charges[j], distances[idx * num_particles + j], decay_constant); // Missing __syncthreads()
        }
    }
}
