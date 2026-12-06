// task: Evaluate the kinetic energy density for DFT (double, sum over orbitals and gradients)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   e_orb: double* - Array of orbital energies
// bounds: N > 0, max_orbs_per_atom > 0
// launch: blockDim.x * blockDim.y * blockDim.z = 1 (single block)
extern "C" __global__ void kernel_entry(double* e_orb, int N, int max_orbs_per_atom) {
    const long long idx = blockIdx.x + blockIdx.y * gridDim.x;

    if (idx >= N) return;

    double kinetic_energy_density = 0.0;
    for (int i = 0; i < max_orbs_per_atom; ++i) {
        int orbital_index = idx * max_orbs_per_atom + i - 1; // Injection point: shifted index by -1
        if (orbital_index < N * max_orbs_per_atom) {
            kinetic_energy_density += e_orb[orbital_index] * e_orb[orbital_index];
        }
    }

    // Ensure all threads have completed their computations
    __syncthreads();

    // Reduce the result to a single thread (thread 0)
    if (threadIdx.x == 0) {
        extern double atomicAdd(double* address, double val);
        atomicAdd(e_orb, kinetic_energy_density);
    }
}
