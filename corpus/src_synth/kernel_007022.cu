// task: Compute average force magnitude for convergence testing (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double safe_sqrt(double x) {
    return sqrtf(x);
}

extern "C" __global__ void kernel_entry(const double* forces, int num_forces, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_forces) return;

    double force_magnitude = safe_sqrt(forces[idx]);
    // Removed the synchronization barrier here
    atomicAdd(result, force_magnitude);
}
