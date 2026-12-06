// task: Compute `double` hydrogen recombination rate.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rho [density in g/cm^3], T [temperature in K], Z [atomic number]
// bounds: rho > 0, T > 0, Z > 1
// launch: grid-stride loop over (rho, T, Z)
extern "C" __global__ void kernel_entry(double* recombination_rate, const double* rho, const double* T, const int* Z, size_t num_elements) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double r = rho[idx];
    double t = T[idx];
    int z = Z[idx];

    // Example recombination rate formula
    double n = r * 1e3; // Convert density to number density in m^-3
    double n_e = n / (1 + exp((2.0 * z - 1) * log(1e14 * t))); // Simplified recombination rate

    recombination_rate[idx] = n_e;
}
