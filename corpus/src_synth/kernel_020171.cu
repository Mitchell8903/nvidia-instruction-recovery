// task: Compute Ewald self-energy term for each charged particle (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* charges - array of particle charges
// bounds: N particles, each charge is a double
// launch: grid-stride loop over particles

__device__ double calculate_self_energy(double q) {
    return 0.5 * q * q;
}

extern "C" __global__ void kernel_entry(double* charges, double* self_energies, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        // Removed __syncthreads()
        self_energies[idx] = calculate_self_energy(charges[idx]);
    }
}
