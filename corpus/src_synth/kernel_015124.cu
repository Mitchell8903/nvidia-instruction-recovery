// task: Compute quark mass from spectral functions (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_spectral_functions, double* d_quark_masses, int num_spectral_points, double normalization_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_spectral_points) return;

    double spectral_function = d_spectral_functions[idx];
    double quark_mass = spectral_function / normalization_factor;

    // Injected WAW data race
    d_quark_masses[0] = quark_mass; // All threads write to the same address
}
