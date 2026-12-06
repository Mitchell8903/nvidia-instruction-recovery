// task: Calculate forces for particles where `m/rho` is precomputed and cached (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_forces,   // [output] Forces for each particle
    const char* d_m_rho_cache,  // [input] Precomputed m/rho values for particles
    long long num_particles)  // [constant] Total number of particles
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float m_over_rho = d_m_rho_cache[idx];
    __syncthreads();  // Missing barrier here
    d_forces[idx] = m_over_rho;  // Example operation: just copy m/rho to force
}
