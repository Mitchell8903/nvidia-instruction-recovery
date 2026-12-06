// task: Evaluate the Fermi-Dirac distribution for electron occupation (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   temperature (T): double; energy (E): double; chemical potential (μ): double; particle number (N): int
// bounds: T > 0, E >= -∞, μ >= -∞, N > 0
// launch: grid stride loop

__device__ double fermi_dirac(double temperature, double energy, double chemical_potential) {
    double argument = (energy - chemical_potential) / (temperature * 1.43878); // Boltzmann constant k_b ≈ 1.43878 eV/K
    if (argument > 0) {
        return 1.0 / (exp(argument) + 1.0);
    } else {
        double exp_argument = exp(-argument);
        return 1.0 - exp_argument;
    }
}

extern "C" __global__ void kernel_entry(double *result, const double *temperatures, const double *energies, const double *chemical_potentials, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        result[idx] = fermi_dirac(temperatures[idx], energies[idx], chemical_potentials[idx]);
    }
}
