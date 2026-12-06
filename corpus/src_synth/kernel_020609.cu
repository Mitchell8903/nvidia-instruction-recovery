// task: Precompute radial integrals for Slater type orbitals for diatomic molecules, double.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r - distance between nuclei (double)
// bounds: 0 <= r <= MAX_R
// launch: grid stride loop over pairs of atoms; ensure atomicity if needed

__device__ double compute_slater_integral(double r, int n) {
    double integral = 0.0;
    for (int k = 1; k <= n; ++k) {
        integral += exp(-k * r) / (double(k) + 1);
    }
    return integral;
}

extern "C" __global__ void kernel_entry(double* results, const double* distances, int num_pairs, int max_r_index) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    double r = distances[idx];
    int n = 2; // Example value for n, can be passed as an argument

    results[idx] = compute_slater_integral(r, n); // Removed __syncthreads()
}
