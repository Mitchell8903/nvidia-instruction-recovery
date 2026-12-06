// task: Compute the vibrational density of states from normal mode analysis (double, eigenvalue solution)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   evals - double* to eigenvalues
// bounds: evals is a valid pointer with at least n elements
// launch: 1D launch with grid size (n + blockDim.x - 1) / blockDim.x and block size blockDim.x

__device__ double compute_vdos(double eval, int n, double temp) {
    if (eval <= 0.0) return 0.0;
    const double boltzmann = 8.61733326e-5; // eV/K
    double omega = sqrt(eval);
    double factor = (omega / (2 * M_PI)) * exp(-omega / temp / boltzmann);
    return factor / (1 - exp(-omega / temp / boltzmann));
}

extern "C" __global__ void kernel_entry(double* evals, double* vdos, int n, double temp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double eval = evals[idx];
    double vdos_val = compute_vdos(eval, n, temp);
    __syncthreads(); // Remove this to introduce a race
    vdos[idx] = vdos_val;
}
