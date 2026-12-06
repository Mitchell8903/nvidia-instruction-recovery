// task: Trapezoidal Rule for double exponential function (exp(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_start (start of integration interval), x_end (end of integration interval),
//         n_segments (number of segments), result_out (output pointer for the integral)
// bounds: n_segments > 0, x_start <= x_end
// launch: grid-stride loop with one block per segment

__device__ double trapz_rule(double x_start, double x_end, int n_segments) {
    double h = (x_end - x_start) / n_segments;
    double sum = 0.5 * ((exp(x_start) + exp(x_end)));
    for (int i = 1; i < n_segments; ++i) {
        sum += exp(x_start + i * h);
    }
    return sum * h;
}

extern "C" __global__ void kernel_entry(double* x_start, double* x_end, int* n_segments, double* result_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double shared_sum[1];
    shared_sum[threadIdx.x] = trapz_rule(x_start[idx], x_end[idx], n_segments[idx]);
    // Removed the synchronization barrier here
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(result_out, shared_sum[0]);
}
