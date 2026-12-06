// task: Simulate Compton scattering for gamma rays (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   energy: double - energy of the incoming gamma ray
// bounds: energy > 0
// launch: grid-stride loop over particles, block size must be >= 1

__device__ double calculateComptonScattering(double energy) {
    // Compton scattering formula: E' = E / (1 + E * m_e * c^2 / h^2)
    const double m_e_c2 = 5.109989461e-3; // mass of electron in GeV/c^2
    const double hbarc = 1.23984197e-3;   // hbar*c in eV*nm
    return energy / (1 + energy * m_e_c2 / (hbarc * hbarc));
}

extern "C" __global__ void kernel_entry(double* energies, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double original_energy = energies[idx];
    double scattered_energy = calculateComptonScattering(original_energy);

    // Bounds check: ensure the energy is positive
    if (scattered_energy <= 0) {
        scattered_energy = original_energy; // Reset to original if invalid
    }

    // Remove the syncthreads() here
    energies[idx] = scattered_energy;
}
