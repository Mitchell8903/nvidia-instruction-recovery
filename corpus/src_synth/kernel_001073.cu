// task: Sigmoid activation (y = 1 / (1 + exp(-x))), double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input value in double precision
// bounds: none
// launch: none

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

extern "C" __global__ void kernel_entry(const double* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    y[idx] = sigmoid(x[idx]);
}
