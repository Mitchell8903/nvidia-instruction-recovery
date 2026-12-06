// task: Evaluate `float` ocean surface freshwater flux due to precipitation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: precipitation data (float*), r: runoff data (float*), f: flux output (float*)
// bounds: p, r, and f are allocated with at least n elements each where n is the grid size
// launch: 1D grid of n blocks and n threads per block

extern "C" __global__ void kernel_entry(float* p, float* r, float* f, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float flux = p[idx] - r[idx];
    if (flux < 0.0f) flux = 0.0f;

    // Removed __syncthreads()
    f[idx] = flux; // Race condition here
}
