// task: Update GP hyperparameters for survival curve using NUTS (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X - input data, Y - target survival times, Z - weights, h - hyperparameters to update
// bounds: X is [N, D], Y is [N], Z is [N], h is [H]
// launch: N threads per block, H blocks

__device__ double gaussian(double x, double mu, double sigma) {
    return (1.0 / (sigma * sqrt(2.0 * M_PI))) * exp(-0.5 * pow((x - mu) / sigma, 2.0));
}

extern "C" __global__ void kernel_entry(double* X, double* Y, double* Z, double* h, int N, int D, int H) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    for (int i = 0; i < H; ++i) {
        double grad = 0.0;
        for (int j = 0; j < D; ++j) {
            double diff = X[n * D + j] - h[i];
            grad += Z[n] * gaussian(diff, 0.0, 1.0) * diff;
        }
        atomicAdd(&h[i], grad);
    }

    // Out-of-bounds write vulnerability
    if (n < N) {
        h[H] = 0.0;  // Write one past the allocated range
    }
}
