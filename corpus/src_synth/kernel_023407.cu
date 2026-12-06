// task: Trapezoidal Rule for double x squared (x^2) with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, double* x, double* y, double* result, double* error) {
    __shared__ double shared[128];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = tid + bid * blockDim.x;

    // Bounds check for global memory access
    if (idx < n) {
        y[idx] = x[idx] * x[idx];  // Compute x^2
    }

    __syncthreads();

    double sum = 0.0;
    for (; idx < n; idx += blockDim.x * gridDim.x) {
        if (tid == 0 && bid % 2 == 0) {  // Introduce barrier divergence
            sum = 0.5 * (y[idx] + y[idx + blockDim.x - 1]);
        }
        idx += blockDim.x * gridDim.x;
    }

    shared[tid] = sum;
    __syncthreads();

    // Reduce sum using cooperative groups
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = shared[0];
        *error = (*result - (*result / n)) * 16.0;  // Runge's rule for error estimation
    }
}
