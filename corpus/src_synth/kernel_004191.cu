// task: Eigenvector Centrality iteration for double scores
// injection_type: safe

#include <cuda_runtime.h>

// args:   x_in: input scores, x_out: output scores, n: number of nodes
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ double clamp(double value) {
    return max(0.0, min(value, 1.0));
}

extern "C" __global__ void kernel_entry(double* x_in, double* x_out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (i != idx) {
            sum += x_in[i];
        }
    }
    x_out[idx] = clamp(sum);
}
