// task: Compute strain energy from bond deviations (double, reduction).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_deviation: input array of bond deviations (double), n_bonds: number of bonds
// bounds: 0 <= i < n_bonds
// launch: grid stride loop, one thread per bond

extern "C" __global__ void kernel_entry(double* d_deviation, double* d_strain_energy, int n_bonds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bonds) return;

    double deviation = d_deviation[idx];
    double strain_energy = 0.5 * deviation * deviation;

    // Reduction to compute total strain energy
    __shared__ double s_strain_energy[256];
    int tid = threadIdx.x;
    s_strain_energy[tid] = strain_energy;

    // Remove the synchronization barrier here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_strain_energy[tid] += s_strain_energy[tid + s];
        }
    }

    if (tid == 0) {
        atomicAdd(d_strain_energy, s_strain_energy[0]);
    }
}
