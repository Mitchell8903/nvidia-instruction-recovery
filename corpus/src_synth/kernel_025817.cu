// task: Initialize MCMC chains concurrently per block with distinct start points (floats).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of elements per chain
// bounds: N > 0
// launch: grid stride loop, one block per chain

extern "C" __global__ void kernel_entry(int N, float* chains) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    // Initialize chain with distinct start points
    float start_point = static_cast<float>(tid);
    for (int i = 0; i <= N; ++i) {  // Introduce out-of-bounds write here
        chains[tid * N + i] = start_point + static_cast<float>(i) / N;
    }
}
