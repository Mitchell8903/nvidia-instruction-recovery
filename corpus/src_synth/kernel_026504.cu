// task: Estimate 1D integral of $f(x) \cdot g(x)$ (fused product) using PCG64 RNG, per-thread state, and atomic float sum, with $g(x)=\sin(x^2)$.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_start - starting point of integration interval, step - grid step, num_threads - number of threads
// bounds: x_start and step must be non-negative; num_threads must be positive
// launch: 1D launch with grid size (num_threads) and block size (1)
extern "C" __global__ void kernel_entry(float* f_values, float* g_values, float* result, int num_threads, float x_start, float step) {
    unsigned int tid = threadIdx.x;
    if (tid >= num_threads) return;

    long long idx = static_cast<long long>(x_start / step) + tid;
    float x = static_cast<float>(idx * step);
    g_values[tid] = sin(x * x);

    __syncthreads();

    f_values[tid] *= g_values[tid];
    result[0] = f_values[tid]; // Remove atomicAdd and replace with non-atomic write
}
