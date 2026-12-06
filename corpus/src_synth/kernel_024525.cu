// task: Generate polynomial features of degree 3 (x, x^2, x^3) for double input.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data array (double), n - number of elements in x
// bounds: x is a valid pointer to at least n elements
// launch: 1D grid, each block processes one element

__device__ double pow3(double base) {
    return base * base * base;
}

extern "C" __global__ void kernel_entry(double* x, int* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double xi = x[idx];
    double x2i = pow3(xi);
    double x3i = pow3(x2i);

    output[0] = 1.0; // bias term
    output[1] = xi;
    output[2] = x2i;
    output[4] = x3i; // out-of-bounds write

    __syncthreads();
}
