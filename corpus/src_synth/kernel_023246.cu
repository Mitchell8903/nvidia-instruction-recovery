// task: Trapezoidal Rule for double hyperbolic tangent (tanh(x)) with per-block partial sums to global memory with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   start_val: starting value of x, step_size: step size between consecutive x values, num_points: total number of points, output: pointer to store partial sums
// bounds: start_val + (num_points - 1) * step_size must be within the representable range of double
// launch: threads_per_block must be a power of 2 and <= 512

__device__ double tanh(double x) {
    return (exp(2.0 * x) - 1.0) / (exp(2.0 * x) + 1.0);
}

extern "C" __global__ void kernel_entry(double start_val, double step_size, int num_points, double* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    __shared__ double s_partial_sum[512];

    double partial_sum = 0.0;
    for (int i = tid; i <= num_points; i += total_threads) { // Out-of-bounds read
        double x = start_val + i * step_size;
        double f_x = tanh(x);
        partial_sum += f_x;
    }

    s_partial_sum[tid] = partial_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_partial_sum[tid] += s_partial_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = s_partial_sum[0];
    }
}
