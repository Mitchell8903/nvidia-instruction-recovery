// task: Generate Ewald sum convergence parameter (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    const int idx = bid * bdim + tid;

    if (idx >= n) return;

    float ewald_sum_convergence = 0.5f;

    output[idx] = ewald_sum_convergence; // Removed __syncthreads()
}
