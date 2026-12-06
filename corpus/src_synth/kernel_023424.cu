// task: Simpson's 3/8 Rule for double natural logarithm (log(x)) with per-block partial sums to global memory with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array of doubles, n: size of the array, result: output double for the integral approximation
// bounds: x is a valid pointer to an array of at least 3 elements, n >= 3
// launch: grid stride loop with block size up to 256

__device__ double f(double x) {
    return log(x);
}

extern "C" __global__ void kernel_entry(const double* x, int n, double* result) {
    extern __shared__ double shared[];

    int idx = threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    if (idx < 3) {
        shared[idx] = f(x[idx]); // Out-of-bounds read here
    } else {
        shared[idx] = 0.0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        result[blockIdx.x * blockDim.x] = ((3.0 / 8.0) * (shared[0] + 3.0 * shared[1] + 3.0 * shared[2]) + shared[3]);
    }
}
