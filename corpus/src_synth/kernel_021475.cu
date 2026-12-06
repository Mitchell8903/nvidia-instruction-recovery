// task: Initialize double moth and flame positions
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* moth_pos, double* flame_pos, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    moth_pos[idx] = static_cast<double>(idx);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    flame_pos[idx] = static_cast<double>(num_particles - idx - 1);
}
