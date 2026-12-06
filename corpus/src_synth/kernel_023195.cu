// task: Simpson's 3/8 Rule for double semicircle top half (sqrt(1-x^2)) with global atomic sum with error estimation (Runge's rule)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x_start (start of interval), x_end (end of interval), n (number of intervals), result_ptr (output result pointer)
// bounds: x_start <= x_end, n is even and >= 8
// launch: grid stride loop with block size of 256

__device__ double f(double x) {
    return sqrt(1 - x * x);
}

extern "C" __global__ void kernel_entry(double x_start, double x_end, int n, double* result_ptr) {
    const int num_intervals = n;
    const int interval_width = (x_end - x_start) / num_intervals;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_intervals) return;

    double a = x_start + idx * interval_width;
    double b = x_start + (idx + 1) * interval_width;
    double c = (2.0 * a + b) / 3.0;
    double d = (a + 2.0 * b) / 3.0;

    __shared__ double shared_sum[256];
    shared_sum[threadIdx.x] = f(a) + f(b) + 3.0 * f(c) + 3.0 * f(d);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result_ptr, shared_sum[0]);
    }
}
