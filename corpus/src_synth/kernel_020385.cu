// task: Compute the free energy profile along a reaction coordinate (double, reweighting histogram data)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: reaction coordinate values (double), weight: weights (double), hist: histogram bins (double)
// bounds: x and weight have the same length n, hist has length m+1
// launch: gridDim.x = m+1, blockDim.x = 1

__device__ double distance(double a, double b) {
    return a - b;
}

extern "C" __global__ void kernel_entry(double* x, double* weight, double* hist, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= m + 1) {
        return;
    }

    double accum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (x[i] <= hist[idx] && x[i] > hist[idx - 1]) {
            accum += weight[i];
        }
    }

    __syncthreads(); // Introduce divergence by moving barrier inside conditional block
    if (idx < m) {
        hist[idx] = accum;
    }
}
