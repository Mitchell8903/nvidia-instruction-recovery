// task: Calculate cohesive energy per atom from total potential energy (double, division by N)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   total_energy (double) - Total potential energy of the system
// bounds: N > 0
// launch: grid-stride loop, N = number of atoms

extern "C" __global__ void kernel_entry(double* total_energy, double* cohesive_energy_per_atom, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Out-of-bounds write: shift index by +1
        double total_energy_val = *total_energy;
        double cohesive_energy_per_atom_val = total_energy_val / static_cast<double>(N);
        cohesive_energy_per_atom[idx] = cohesive_energy_per_atom_val;  // Writes into the element one past the allocated range
    }
}
