// task: Calculate Lennard-Jones potential energy (float, per particle).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r: distance between particles, epsilon: interaction energy, sigma: length scale
// bounds: r > 0, epsilon > 0, sigma > 0
__device__ float lennard_jones_potential(float r, float epsilon, float sigma) {
    if (r >= sigma) return 0.0f;
    float ratio = sigma / r;
    float ratio2 = ratio * ratio;
    float ratio6 = ratio2 * ratio2 * ratio2;
    return 4.0f * epsilon * (ratio6 * ratio6 - ratio6);
}

extern "C" __global__ void kernel_entry(float* distances, float* epsilons, float* sigmas, float* energies, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float r = distances[idx];
    float epsilon = epsilons[idx];
    float sigma = sigmas[idx];
    energies[idx] = lennard_jones_potential(r, epsilon, sigma); // Removed __syncthreads()
}
