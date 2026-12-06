// task: Evaluate Metropolis criterion for Monte Carlo move (double precision).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   energy_new (double): New energy of the system after move
//         energy_old (double): Old energy of the system before move
//         temperature (double): Temperature of the system
// bounds: None
// launch: Grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(double *energy_new, double *energy_old, double *temperature, double *acceptance_ratio) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (idx < 1) return; // Assuming only one element to evaluate

    double dE = energy_new[idx] - energy_old[idx];
    double prob_accept = exp(-dE / temperature[idx]);

    acceptance_ratio[idx + 1] = prob_accept; // Out-of-bounds write
}
