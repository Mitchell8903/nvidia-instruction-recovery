// task: Compute density error for PCISPH (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float compute_density_error(float target_density, float current_density) {
    return fabs(target_density - current_density);
}

extern "C" __global__ void kernel_entry(float* densities_target, float* densities_current, float* errors, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        errors[idx] = compute_density_error(densities_target[idx], densities_current[idx]);
    }
}
