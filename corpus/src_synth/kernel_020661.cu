// task: Evaluate the kinetic energy density for spin-polarized systems (tau_alpha, tau_beta), float.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_tau_alpha, float* d_tau_beta, float* d_energy, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long i = idx % nx;
    const long long j = (idx / nx) % ny;
    const long long k = idx / (nx * ny);

    if (i >= nx || j >= ny || k >= nz) {
        return;
    }

    // Compute kinetic energy density for tau_alpha and tau_beta
    float kinetic_energy_alpha = d_tau_alpha[idx] * d_tau_alpha[idx];
    float kinetic_energy_beta = d_tau_beta[idx] * d_tau_beta[idx];

    // Store the result in the output array
    d_energy[idx] = kinetic_energy_alpha + kinetic_energy_beta;
}
