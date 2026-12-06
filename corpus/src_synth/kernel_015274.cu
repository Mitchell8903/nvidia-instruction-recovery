// task: Evaluate `double` SPH particle entropy in-place.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double compute_entropy(double density) {
    const double kB = 1.380649e-23; // Boltzmann constant in J/K
    return kB * (density * log(density));
}

extern "C" __global__ void kernel_entry(double* particles, long long nparticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nparticles) {
        double density = particles[idx];
        particles[idx] = compute_entropy(density); // Removed __syncthreads()
    }
}
