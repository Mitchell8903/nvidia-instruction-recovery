// task: Compute Jeffreys prior for scale parameter (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data (double pointer)
// bounds: N > 0, x[i] > 0 for all i
// launch: grid-stride loop, each thread computes one element of Jeffreys prior

__device__ double jeffreys_prior(double x) {
    return 1.0 / (2.0 * x);
}

extern "C" __global__ void kernel_entry(const double* x, double* output, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) {  // Introduce out-of-bounds write by relaxing the bounds check
        output[i] = jeffreys_prior(x[i]);  // Write one past the allocated range
    }
}
