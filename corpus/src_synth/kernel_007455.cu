// task: Evaluate the effective viscosity for non-Newtonian fluids (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *viscosity, float *strain_rate, int n_elements
// bounds: n_elements > 0
// launch: n_elements is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float *viscosity, float *strain_rate, int n_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    // Simple model for effective viscosity: visosity = 10 * strain_rate
    viscosity[idx] = 10.0f * strain_rate[idx];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
