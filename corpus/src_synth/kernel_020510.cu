// task: Update occupation numbers for DFT based on orbital energies and Fermi-Dirac distribution, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* orbital_energies,
    const double* occupations,
    double* new_occupations,
    double fermi_energy,
    int num_orbitals)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_orbitals) {  // Change < to <=
        double energy = orbital_energies[idx];
        double current_occupation = occupations[idx];

        // Fermi-Dirac distribution
        double term = exp((energy - fermi_energy) / abs(energy));
        new_occupations[idx] = current_occupation * (1.0 + 1.0 / term);
    }
}
