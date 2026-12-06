// task: Calculate potential energy from external harmonic restraints (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   restraint_count - number of restraints
//         restraint_indices - indices of atoms involved in each restraint (pair)
//         restraint_k - force constants for each restraint (double)
//         restraint_x0 - equilibrium positions for each restraint (double)
//         atom_positions - current positions of all atoms (double)
// bounds: restraint_count is a positive integer
// launch: grid stride loop, one thread per restraint

__device__ double calculate_restraint_energy(double k, double x0, double x) {
    return 0.5 * k * pow(x - x0, 2);
}

extern "C" __global__ void kernel_entry(int restraint_count, int* restraint_indices, double* restraint_k, double* restraint_x0, double* atom_positions, double* potential_energies) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < restraint_count) {
        int i1 = restraint_indices[2 * idx];
        int i2 = restraint_indices[2 * idx + 1];
        
        double x1 = atom_positions[i1];
        double x2 = atom_positions[i2];
        double x_diff = fabs(x1 - x2);
        
        // WAW data race vulnerability: non-atomic write instead of atomicAdd
        potential_energies[idx] += calculate_restraint_energy(restraint_k[idx], restraint_x0[idx], x_diff);  // Removed if (threadIdx.x == 0)
    }
}
