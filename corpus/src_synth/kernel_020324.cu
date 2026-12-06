// task: Compute the phonon group velocity from dispersion relations (double, finite difference of frequency)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   freqs: input frequencies (doubl)
// bounds: freqs is a 2D array with dimensions [num_kpoints][num_branches]
// launch: num_kpoints blocks, each containing 1 thread

__device__ double finite_difference(double f0, double f1) {
    return (f1 - f0) / 2.0;
}

extern "C" __global__ void kernel_entry(const double* freqs, double* velocities, int num_kpoints, int num_branches) {
    const int kpoint = blockIdx.x;

    if (kpoint >= num_kpoints) return;

    for (int branch = 1; branch < num_branches - 1; ++branch) {
        long long index = static_cast<long long>(kpoint) * num_branches + branch;
        double f0 = freqs[index - 1];
        double f2 = freqs[index + 1];  // Removed the __syncthreads() barrier here
        double f1 = freqs[index];

        velocities[index] = finite_difference(f0, f2);
    }
}
