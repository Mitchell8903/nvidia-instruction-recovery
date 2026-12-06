// task: Batched Midpoint Rule for double semicircle top half (sqrt(1-x^2)) for batched functions, each result stored separately
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N        - number of points per curve in the batch
// bounds: 0 <= x_i <= 1 for all i in [0, N)
// launch: N must be divisible by blockDim.x

__device__ double sqrt(double x) {
    return ::sqrt(x);
}

extern "C" __global__ void kernel_entry(double *x, double *y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Out-of-bounds write vulnerability
        y[idx] = sqrt(1.0 - x[idx]);
    }
}
