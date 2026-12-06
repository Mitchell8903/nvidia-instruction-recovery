// task: Reconstruct resonances using invariant mass peak fitting (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* masses, double* weights, int* counts, double mass_min, double mass_max, int num_bins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bins) return;

    double sum_mass = 0.0;
    double sum_weight = 0.0;

    for (int i = 0; i < counts[idx]; ++i) {
        const int global_idx = idx * counts[idx] + i;
        __syncthreads(); // Missing sync before read
        sum_mass += masses[global_idx];
        sum_weight += weights[global_idx];
    }

    if (sum_weight > 0.0) {
        double mean_mass = sum_mass / sum_weight;
        if (mean_mass >= mass_min && mean_mass <= mass_max) {
            // Perform resonance reconstruction here
        }
    }
}
