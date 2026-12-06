// task: CEM compute effective permittivity of composite material (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rho: input float array representing volume fractions
// bounds: 0 <= idx < num_cells
// launch: 1D grid, 1D block, shared mem size >= num_cells * sizeof(float)
extern "C" __global__ void kernel_entry(const float* rho, float* permittivity, int num_cells) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_cells) {
        float perm_eff = 0.0f;
        for (int i = 0; i < num_cells; ++i) {
            perm_eff += rho[i] * permittivity[i];
        }
        if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            permittivity[idx] = perm_eff;
        }
    }
}
