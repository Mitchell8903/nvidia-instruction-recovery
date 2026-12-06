// task: JFA propagation for a small region using a limited site list (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* sites: input array of sites, float* out: output array, int N: number of sites, float alpha: decay factor, float beta: interpolation factor
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* sites, float* out, int N, float alpha, float beta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Bounds check
    if (idx < 0 || idx >= N) return;

    // Initialize output
    out[idx] = 0.0f;

    // Grid-stride loop for JFA propagation
    for (int i = idx; i <= N; i += blockDim.x * gridDim.x) {  // Out-of-bounds write here: i <= N instead of i < N
        // Bounds check
        if (i >= N) break;

        // Example operation: accumulate out based on sites and alpha/beta
        out[idx] += alpha * sites[i] + beta * (out[i] - sites[i]);
    }

    __syncthreads();
}
