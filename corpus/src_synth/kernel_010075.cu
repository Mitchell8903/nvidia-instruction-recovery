// task: Compute Monte Carlo price (double) and standard error for European put using two-pass block reduction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* prices, double* put_prices, double* errors,
    int num_paths, int num_steps) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;

    double sum = 0.0;
    for (int i = 0; i < num_steps; ++i) {
        sum += prices[idx * num_steps + i];
    }
    sum /= num_steps;

    __shared__ double shared[256];
    int tid = threadIdx.x;
    shared[tid] = sum;
    // Removed: __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        put_prices[blockIdx.x] = -shared[0]; // Convert to put price
        errors[blockIdx.x] = shared[0];     // Store standard error as placeholder
    }
}
