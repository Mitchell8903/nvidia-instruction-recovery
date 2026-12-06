// task: Compute `double` sea ice energy budget.
// injection_type: safe

#include <cuda_runtime.h>

// args:   sea_ice_state: pointer to device array of sea ice state doubles
// bounds: n >= 1, sea_ice_state[n] is accessible
// launch: grid stride loop with n threads

__device__ double compute_energy(double temperature, double albedo) {
    return temperature * (1.0 - albedo);
}

extern "C" __global__ void kernel_entry(const double* sea_ice_state, double* energy_budget, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    const double temperature = sea_ice_state[idx];
    const double albedo = 0.75; // Example albedo value

    __shared__ double shared_energy[256];

    double energy = compute_energy(temperature, albedo);
    shared_energy[threadIdx.x] = energy;
    __syncthreads();

    long long s_idx = threadIdx.x * 2;
    while (s_idx < blockDim.x) {
        if (s_idx + 1 < blockDim.x) shared_energy[s_idx] += shared_energy[s_idx + 1];
        s_idx *= 2;
    }

    if (threadIdx.x == 0) energy_budget[blockIdx.x] = shared_energy[0];
}
