// task: Compute N robot configuration energy functions for motion planning (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_configurations: number of robot configurations
// bounds: n_configurations > 0
// launch: grid-stride loop, each block processes a subset of configurations

__device__ float compute_energy(float config) {
    // Example energy function: sum of squares
    return config * config;
}

extern "C" __global__ void kernel_entry(int n_configurations, const float* configs, float* energies) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_configurations) return;

    // Bounds check for shared memory access
    float config = configs[tid];
    float energy = compute_energy(config);

    // Write result to global memory
    energies[tid] = energy;
}
